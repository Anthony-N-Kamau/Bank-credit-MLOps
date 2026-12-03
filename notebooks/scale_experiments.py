# Databricks notebook source
# MAGIC %md
# MAGIC # Machine Learning at Scale
# MAGIC Benchmarks single-node vs distributed approaches on synthetic data. `scale_factor` 100 = 3 million rows.

# COMMAND ----------

# MAGIC %pip install lightgbm --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration
# MAGIC Settings and timing helpers.

# COMMAND ----------

import re
import time
import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc
import lightgbm as lgb
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

dbutils.widgets.text("scale_factor", "100")
SCALE_FACTOR = int(dbutils.widgets.get("scale_factor"))   # 30,000 rows x scale_factor

CATALOG = "bank_mlops"
SCHEMA = "credit"
GOLD = f"{CATALOG}.{SCHEMA}.gold_features"
SCALED_RAW = f"{CATALOG}.{SCHEMA}.gold_features_scaled_raw"
SCALED = f"{CATALOG}.{SCHEMA}.gold_features_scaled"
BENCH_TABLE = f"{CATALOG}.{SCHEMA}.scale_benchmarks"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.default_model"
MODEL_URI = f"models:/{MODEL_NAME}@champion"
TARGET = "default_next_month"
SEED = 42
NOISE_SCALE = 0.05
ID_STRIDE = 1_000_000  # client_id offset per replica
QUERY_ID_RANGE = (5_000_000, 5_029_999)  # client_id slice of one replica

mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user()").collect()[0][0]
mlflow.set_experiment(f"/Users/{user}/credit_default")

results = []

def timed(fn) -> tuple:
    """Run `fn` and return (result, seconds)."""
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start

def record(experiment: str, approach: str, rows: int, seconds: float, note: str = "") -> None:
    """Store and print one benchmark result."""
    results.append({"experiment": experiment, "approach": approach, "rows": int(rows),
                    "seconds": round(float(seconds), 2), "note": note})
    print(f"[{experiment}] {approach}: {seconds:.1f}s  ({rows:,} rows) {note}")

print(f"Scale factor {SCALE_FACTOR} -> about {30000 * SCALE_FACTOR:,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Champion model
# MAGIC Load the model and its feature list.

# COMMAND ----------

loaded = mlflow.pyfunc.load_model(MODEL_URI)
FEATURES = loaded.metadata.get_input_schema().input_names()
lgbm_model = loaded.unwrap_python_model().model   # the underlying LightGBM model
print(f"{len(FEATURES)} features; model type: {type(lgbm_model).__name__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scaled dataset
# MAGIC Replicate the data with noise and shuffle it.

# COMMAND ----------

# Columns that get noise
CONTINUOUS = [c for c in FEATURES if c.startswith(("bill_amt", "pay_amt")) or c in
              ["limit_bal", "avg_bill", "avg_pay_amt", "util_ratio", "avg_util_ratio",
               "pay_to_bill_ratio", "bill_trend"]]

# One copy of the data per replica
replicas = F.broadcast(spark.range(SCALE_FACTOR).withColumnRenamed("id", "replica"))
scaled = (spark.table(GOLD).crossJoin(replicas)
          .withColumn("client_id", F.col("client_id").cast("long") + F.col("replica") * ID_STRIDE))

for i, c in enumerate(CONTINUOUS):
    scaled = scaled.withColumn(
        c, F.when(F.col("replica") == 0, F.col(c))
            .otherwise(F.col(c) * (1 + NOISE_SCALE * F.randn(100 + i))))

scaled = (scaled
          .select("client_id", "split", TARGET, *[F.col(c).cast("double").alias(c) for c in FEATURES])
          .orderBy(F.rand(1)))

_, secs = timed(lambda: (scaled.write.mode("overwrite")
                         .option("overwriteSchema", "true").saveAsTable(SCALED_RAW)))
N_ROWS = spark.table(SCALED_RAW).count()
record("data generation", "spark write", N_ROWS, secs, "replicate, add noise, shuffle, write Delta")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Experiment 1: storage layout
# MAGIC Same query on an unclustered vs a liquid clustered table.

# COMMAND ----------

_, secs = timed(lambda: (
    spark.sql(f"CREATE OR REPLACE TABLE {SCALED} CLUSTER BY (client_id) AS SELECT * FROM {SCALED_RAW}"),
    spark.sql(f"OPTIMIZE {SCALED}")))
record("table build", "liquid clustering + OPTIMIZE", N_ROWS, secs, "one-off cost")

lo, hi = QUERY_ID_RANGE

def selective_query(table: str) -> list:
    """Count rows and average the limit for one client_id slice."""
    return spark.sql(f"SELECT COUNT(*) AS c, AVG(limit_bal) AS a FROM {table} "
                     f"WHERE client_id BETWEEN {lo} AND {hi}").collect()

def best_of(table: str, runs: int = 3) -> float:
    """Fastest of `runs` query timings, in seconds."""
    times = []
    for _ in range(runs):
        _, s = timed(lambda: selective_query(table))
        times.append(s)
    return min(times)

record("selective query", "unclustered", N_ROWS, best_of(SCALED_RAW), "best of 3")
record("selective query", "liquid clustering", N_ROWS, best_of(SCALED), "best of 3")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Experiment 2: batch scoring
# MAGIC Driver-side pandas vs a pandas UDF.

# COMMAND ----------

def score_single_node():
    """Collect to pandas and score on the driver."""
    pdf = spark.table(SCALED).select(*FEATURES).toPandas()
    return lgbm_model.predict_proba(pdf[FEATURES])[:, 1]

try:
    _, secs = timed(score_single_node)
    record("batch scoring", "single-node", N_ROWS, secs, "toPandas + predict on driver")
except Exception as e:
    record("batch scoring", "single-node", N_ROWS, float("nan"), f"failed: {type(e).__name__}")

@F.pandas_udf("double")
def score_udf(batch: pd.DataFrame) -> pd.Series:
    """Score one batch of rows with the LightGBM model."""
    return pd.Series(lgbm_model.predict_proba(batch[FEATURES])[:, 1])

def score_distributed():
    """Score across Spark tasks without storing the output."""
    (spark.table(SCALED)
     .select("client_id", score_udf(F.struct(*FEATURES)).alias("p"))
     .write.format("noop").mode("overwrite").save())

_, secs = timed(score_distributed)
record("batch scoring", "distributed pandas UDF", N_ROWS, secs, "parallel across Spark tasks")

# COMMAND ----------

# Correctness: both paths must produce identical probabilities
sample = spark.table(SCALED).orderBy("client_id").limit(1000)
sample_pdf = sample.toPandas()
single = lgbm_model.predict_proba(sample_pdf[FEATURES])[:, 1]
dist = (sample.select("client_id", score_udf(F.struct(*FEATURES)).alias("p"))
        .toPandas().set_index("client_id").loc[sample_pdf["client_id"], "p"].values)
if not np.allclose(single, dist, atol=1e-9):
    raise ValueError("Distributed scoring differs from single-node!")
print("Distributed and single-node predictions match")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Experiment 3: training
# MAGIC scikit-learn vs Spark ML logistic regression.

# COMMAND ----------

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

train_sdf = spark.table(SCALED).filter("split = 'train'")
N_TRAIN = train_sdf.count()

try:
    train_pdf, load_secs = timed(lambda: train_sdf.select(*FEATURES, TARGET).toPandas())
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=100))])
    _, secs = timed(lambda: pipe.fit(train_pdf[FEATURES], train_pdf[TARGET]))
    record("logistic regression training", "single-node scikit-learn", N_TRAIN, secs,
           f"fit only; loading to pandas took {load_secs:.1f}s")
except Exception as e:
    record("logistic regression training", "single-node scikit-learn", N_TRAIN, float("nan"),
           f"failed: {type(e).__name__}")

try:
    from pyspark.ml.feature import VectorAssembler, StandardScaler as SparkScaler
    from pyspark.ml.classification import LogisticRegression as SparkLR
    from pyspark.ml import Pipeline as SparkPipeline

    spark_pipe = SparkPipeline(stages=[
        VectorAssembler(inputCols=FEATURES, outputCol="raw_features"),
        SparkScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
        SparkLR(featuresCol="features", labelCol=TARGET, maxIter=100),
    ])
    _, secs = timed(lambda: spark_pipe.fit(train_sdf))
    record("logistic regression training", "distributed Spark ML", N_TRAIN, secs, "full pipeline fit")
except Exception as e:
    record("logistic regression training", "distributed Spark ML", N_TRAIN, float("nan"),
           f"not supported on this compute: {type(e).__name__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Experiment 4: hyperparameter search
# MAGIC Sequential vs parallel `mapInPandas` trials.

# COMMAND ----------

base_pdf = spark.table(GOLD).filter("split = 'train'").toPandas()
Xb = base_pdf[FEATURES].astype("float64").values
yb = base_pdf[TARGET].astype(int).values
X_tr, X_va, y_tr, y_va = train_test_split(Xb, yb, test_size=0.2, stratify=yb, random_state=SEED)

# Random LightGBM configurations
rng = np.random.default_rng(SEED)
N_TRIALS = 16
configs = pd.DataFrame({
    "trial": range(N_TRIALS),
    "num_leaves": rng.choice([15, 31, 63, 127], N_TRIALS),
    "learning_rate": np.exp(rng.uniform(np.log(0.02), np.log(0.15), N_TRIALS)),
    "min_child_samples": rng.choice([20, 50, 100], N_TRIALS),
    "subsample": rng.uniform(0.6, 1.0, N_TRIALS),
    "colsample_bytree": rng.uniform(0.6, 1.0, N_TRIALS),
})

def run_trial(row: pd.Series, n_jobs: int) -> float:
    """Train one configuration and return its validation AUC."""
    m = lgb.LGBMClassifier(
        n_estimators=300, num_leaves=int(row["num_leaves"]), learning_rate=float(row["learning_rate"]),
        min_child_samples=int(row["min_child_samples"]), subsample=float(row["subsample"]),
        subsample_freq=1, colsample_bytree=float(row["colsample_bytree"]),
        n_jobs=n_jobs, verbose=-1, random_state=SEED)
    m.fit(X_tr, y_tr)
    return float(roc_auc_score(y_va, m.predict_proba(X_va)[:, 1]))

def sequential_search():
    """Run all trials one after another."""
    return [(int(r["trial"]), run_trial(r, -1)) for _, r in configs.iterrows()]

seq_out, secs = timed(sequential_search)
record("hyperparameter search", "sequential", N_TRIALS, secs, f"{N_TRIALS} trials; rows = trials")

def tune_batch(iterator):
    """Run the trials in each Spark partition."""
    for pdf in iterator:
        rows = [(int(r["trial"]), run_trial(r, 1)) for _, r in pdf.iterrows()]
        yield pd.DataFrame(rows, columns=["trial", "val_auc"])

def parallel_search():
    """Run all trials in parallel with Spark."""
    sdf = spark.createDataFrame(configs).repartition(N_TRIALS)
    return sdf.mapInPandas(tune_batch, "trial long, val_auc double").toPandas()

par_out, secs = timed(parallel_search)
record("hyperparameter search", "parallel mapInPandas", N_TRIALS, secs, f"{N_TRIALS} trials; rows = trials")

print(f"Best val AUC  sequential: {max(a for _, a in seq_out):.4f}  parallel: {par_out['val_auc'].max():.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Experiment 5: many models
# MAGIC One LightGBM model per segment with `applyInPandas`.

# COMMAND ----------

def train_segment(pdf: pd.DataFrame) -> pd.DataFrame:
    """Train one model for a segment and report its test AUC."""
    import time as _t
    import lightgbm as _lgb
    from sklearn.metrics import roc_auc_score as _auc

    start = _t.perf_counter()
    tr, te = pdf[pdf["split"] == "train"], pdf[pdf["split"] == "test"]
    auc = float("nan")
    if len(te) > 0 and tr[TARGET].nunique() > 1 and te[TARGET].nunique() > 1:
        m = _lgb.LGBMClassifier(n_estimators=100, n_jobs=1, verbose=-1)
        m.fit(tr[FEATURES], tr[TARGET])
        auc = float(_auc(te[TARGET], m.predict_proba(te[FEATURES])[:, 1]))
    return pd.DataFrame({
        "education": [float(pdf["education"].iloc[0])],
        "marriage": [float(pdf["marriage"].iloc[0])],
        "n_rows": [len(pdf)],
        "test_auc": [auc],
        "train_seconds": [_t.perf_counter() - start],
    })

seg_schema = "education double, marriage double, n_rows long, test_auc double, train_seconds double"

def many_models():
    """Train one model per education and marriage group."""
    return (spark.table(SCALED).select("split", TARGET, *FEATURES)
            .groupBy("education", "marriage")
            .applyInPandas(train_segment, seg_schema).toPandas())

seg_pdf, secs = timed(many_models)
record("many models", "distributed applyInPandas", N_ROWS, secs,
       f"{len(seg_pdf)} segment models; sum of per-model time {seg_pdf['train_seconds'].sum():.0f}s")
display(seg_pdf.sort_values(["education", "marriage"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results
# MAGIC `speedup` is relative to the first approach of each experiment.

# COMMAND ----------

res = pd.DataFrame(results)
res["baseline_seconds"] = res.groupby("experiment")["seconds"].transform("first")
res["speedup"] = (res["baseline_seconds"] / res["seconds"]).round(2)
res = res.drop(columns="baseline_seconds")
display(res)

# COMMAND ----------

(spark.createDataFrame(res.fillna({"seconds": -1.0}))
 .withColumn("scale_factor", F.lit(SCALE_FACTOR))
 .withColumn("recorded_at", F.current_timestamp())
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(BENCH_TABLE))

with mlflow.start_run(run_name="scale_experiments"):
    mlflow.set_tag("stage", "benchmark")
    mlflow.log_param("scale_factor", SCALE_FACTOR)
    mlflow.log_param("rows", N_ROWS)
    for _, r in res.dropna(subset=["seconds"]).iterrows():
        name = re.sub(r"[^0-9a-zA-Z_\-\. /]", "_", f"{r['experiment']} | {r['approach']}")
        mlflow.log_metric(name + " seconds", float(r["seconds"]))

print(f"Saved benchmarks to {BENCH_TABLE} and MLflow")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Clean up (optional)
# MAGIC Drop the large scaled tables.

# COMMAND ----------

# spark.sql(f"DROP TABLE IF EXISTS {SCALED_RAW}")
# spark.sql(f"DROP TABLE IF EXISTS {SCALED}")
