# Databricks notebook source
# MAGIC %md
# MAGIC # Drift Monitoring and Fairness
# MAGIC Simulate drift, compute PSI and KS, apply a retraining rule and audit fairness.

# COMMAND ----------

# MAGIC %pip install lightgbm --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration
# MAGIC Settings, retraining thresholds and the champion model.

# COMMAND ----------

import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc
from mlflow import MlflowClient
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, average_precision_score
from pyspark.sql import functions as F

dbutils.widgets.dropdown("trigger_retrain", "false", ["false", "true"])
dbutils.widgets.dropdown("create_lakehouse_monitor", "false", ["false", "true"])
TRIGGER_RETRAIN = dbutils.widgets.get("trigger_retrain") == "true"
CREATE_MONITOR = dbutils.widgets.get("create_lakehouse_monitor") == "true"

CATALOG = "bank_mlops"
SCHEMA = "credit"
GOLD = f"{CATALOG}.{SCHEMA}.gold_features"
PREDICTIONS = f"{CATALOG}.{SCHEMA}.batch_predictions"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.default_model"
MODEL_URI = f"models:/{MODEL_NAME}@champion"
TARGET = "default_next_month"
SEED = 42

# Retraining rule thresholds
PSI_SIGNIFICANT = 0.25
MIN_FEATURES_DRIFTED = 3
MAX_AUC_DROP = 0.03
PSI_MODERATE = 0.10
# Fairness review thresholds
DISPARATE_IMPACT_MIN = 0.80
TPR_GAP_MAX = 0.10

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
user = spark.sql("SELECT current_user()").collect()[0][0]

champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
THRESHOLD = float(champion.tags.get("threshold", 0.5))
BASELINE_AUC = float(client.get_run(champion.run_id).data.metrics["test_auc"])

loaded = mlflow.pyfunc.load_model(MODEL_URI)
FEATURES = loaded.metadata.get_input_schema().input_names()

print(f"Champion version {champion.version} | baseline test AUC {BASELINE_AUC:.4f} | threshold {THRESHOLD:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data
# MAGIC Reference is the train split; production is the test split.

# COMMAND ----------

gold_pdf = spark.table(GOLD).toPandas()
reference = gold_pdf[gold_pdf["split"] == "train"].reset_index(drop=True)
production_base = gold_pdf[gold_pdf["split"] == "test"].reset_index(drop=True)

def score(df: pd.DataFrame) -> np.ndarray:
    """Probability of default for each row."""
    return np.asarray(loaded.predict(df[FEATURES].astype("float64")), dtype=float)

reference_scores = score(reference)
print(f"reference={len(reference):,} rows  production base={len(production_base):,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature recomputation
# MAGIC Rebuild engineered features after raw data changes.

# COMMAND ----------

PAY = [f"pay_{i}" for i in range(1, 7)]
BILL = [f"bill_amt{i}" for i in range(1, 7)]
PAYAMT = [f"pay_amt{i}" for i in range(1, 7)]

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute the engineered features from the raw columns."""
    out = df.copy()
    limit = out["limit_bal"].clip(lower=1.0)
    out["avg_bill"] = out[BILL].mean(axis=1)
    out["avg_pay_amt"] = out[PAYAMT].mean(axis=1)
    out["util_ratio"] = out["bill_amt1"] / limit
    out["avg_util_ratio"] = out["avg_bill"] / limit
    out["pay_to_bill_ratio"] = out[PAYAMT].sum(axis=1) / out[BILL].clip(lower=0).sum(axis=1).clip(lower=1.0)
    out["avg_delay"] = out[PAY].mean(axis=1)
    out["max_delay"] = out[PAY].max(axis=1)
    out["months_delayed"] = (out[PAY] > 0).sum(axis=1)
    out["bill_trend"] = (out["bill_amt1"] - out["bill_amt6"]) / limit
    return out

engineered_cols = ["avg_bill", "avg_pay_amt", "util_ratio", "avg_util_ratio", "pay_to_bill_ratio",
                   "avg_delay", "max_delay", "months_delayed", "bill_trend"]
recomputed = engineer(production_base)
for c in engineered_cols:
    if not np.allclose(recomputed[c].astype(float), production_base[c].astype(float), atol=1e-6):
        raise ValueError(f"Mismatch in {c}")
print("Feature recomputation matches the stored gold features")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Drift scenarios
# MAGIC `stable`, `moderate` and `severe`. Labels are unchanged.

# COMMAND ----------

def apply_drift(df: pd.DataFrame, share_late: float, extra_delay: int, bill_mult: float,
                pay_mult: float, limit_mult: float, seed: int) -> pd.DataFrame:
    """Simulate stress: later payments, higher bills, lower payments and limits."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    # Pick the clients who pay later
    late = rng.random(len(out)) < share_late
    for i, col in enumerate(PAY):
        bump = extra_delay if i < 3 else max(extra_delay - 1, 0)   # recent months hit hardest
        out[col] = np.clip(out[col].astype(float) + late * bump, -2, 8)
    # Scale bills, payments and limits
    out[BILL] = out[BILL].astype(float) * bill_mult
    out[PAYAMT] = out[PAYAMT].astype(float) * pay_mult
    out["limit_bal"] = out["limit_bal"].astype(float) * limit_mult
    return engineer(out)

scenarios = {
    "stable": production_base.copy(),
    "moderate": apply_drift(production_base, 0.20, 1, 1.10, 0.90, 0.95, SEED),
    "severe": apply_drift(production_base, 0.40, 2, 1.30, 0.70, 0.85, SEED + 1),
}
scenario_scores = {name: score(df) for name, df in scenarios.items()}
print({name: round(float(s.mean()), 4) for name, s in scenario_scores.items()}, "<- mean predicted default probability")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Drift metrics
# MAGIC PSI and KS per feature and for the model score.

# COMMAND ----------

def psi(reference_values, current_values, bins: int = 10) -> float:
    """Population Stability Index between a reference and a current sample."""
    ref = np.asarray(reference_values, dtype=float)
    cur = np.asarray(current_values, dtype=float)
    if len(np.unique(ref)) <= bins:                      # discrete feature: one bin per value
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([(ref == c).mean() for c in cats])
        c_ = np.array([(cur == c).mean() for c in cats])
    else:                                                # continuous: reference deciles
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, bins=edges)[0] / len(ref)
        c_ = np.histogram(cur, bins=edges)[0] / len(cur)
    r, c_ = np.clip(r, 1e-4, None), np.clip(c_, 1e-4, None)
    return float(np.sum((c_ - r) * np.log(c_ / r)))

def psi_status(value: float) -> str:
    """Label a PSI value as stable, moderate or significant."""
    return "significant" if value > PSI_SIGNIFICANT else ("moderate" if value > PSI_MODERATE else "stable")

# PSI and KS for every feature and for the model score
rows = []
for name, df in scenarios.items():
    for feat in FEATURES:
        p = psi(reference[feat], df[feat])
        ks = ks_2samp(reference[feat].astype(float), df[feat].astype(float))
        rows.append((name, feat, p, float(ks.statistic), float(ks.pvalue), psi_status(p)))
    p = psi(reference_scores, scenario_scores[name])
    ks = ks_2samp(reference_scores, scenario_scores[name])
    rows.append((name, "model_score", p, float(ks.statistic), float(ks.pvalue), psi_status(p)))

drift_pdf = pd.DataFrame(rows, columns=["scenario", "feature", "psi", "ks_statistic", "ks_pvalue", "status"])

(spark.createDataFrame(drift_pdf)
 .withColumn("computed_at", F.current_timestamp())
 .write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(f"{CATALOG}.{SCHEMA}.drift_metrics"))

summary = (drift_pdf.groupby("scenario")
           .agg(features_significant=("status", lambda s: int((s == "significant").sum())),
                features_moderate=("status", lambda s: int((s == "moderate").sum())),
                max_psi=("psi", "max")).round(3))
display(summary.reset_index())

# COMMAND ----------

# Top drifting features in the severe scenario
display(drift_pdf[drift_pdf["scenario"] == "severe"].sort_values("psi", ascending=False).head(10).round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Performance by scenario
# MAGIC AUC and flag rate against the champion baseline.

# COMMAND ----------

perf_rows = []
for name, df in scenarios.items():
    s = scenario_scores[name]
    y = df[TARGET].astype(int).values
    perf_rows.append((name, len(df), float(roc_auc_score(y, s)), float(average_precision_score(y, s)),
                      float(s.mean()), float((s >= THRESHOLD).mean()), float(y.mean()),
                      BASELINE_AUC, BASELINE_AUC - float(roc_auc_score(y, s))))

perf_pdf = pd.DataFrame(perf_rows, columns=["scenario", "rows", "auc", "pr_auc", "mean_score",
                                            "flagged_rate", "actual_default_rate", "baseline_auc", "auc_drop"])

(spark.createDataFrame(perf_pdf)
 .withColumn("computed_at", F.current_timestamp())
 .write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(f"{CATALOG}.{SCHEMA}.monitoring_metrics"))

display(perf_pdf.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Retraining trigger
# MAGIC Retrain on 3+ drifted features, score PSI above 0.25 or an AUC drop above 0.03.

# COMMAND ----------

trigger_rows = []
for name in scenarios:
    d = drift_pdf[drift_pdf["scenario"] == name]
    n_high = int(((d["feature"] != "model_score") & (d["psi"] > PSI_SIGNIFICANT)).sum())
    score_psi = float(d.loc[d["feature"] == "model_score", "psi"].iloc[0])
    auc_drop = float(perf_pdf.loc[perf_pdf["scenario"] == name, "auc_drop"].iloc[0])

    reasons = []
    if n_high >= MIN_FEATURES_DRIFTED:
        reasons.append(f"{n_high} features with PSI > {PSI_SIGNIFICANT}")
    if score_psi > PSI_SIGNIFICANT:
        reasons.append(f"score PSI {score_psi:.2f}")
    if auc_drop > MAX_AUC_DROP:
        reasons.append(f"AUC drop {auc_drop:.3f}")

    trigger_rows.append((name, n_high, score_psi, auc_drop, bool(reasons), "; ".join(reasons) or "no trigger"))

trig_pdf = pd.DataFrame(trigger_rows, columns=["scenario", "features_psi_high", "score_psi",
                                               "auc_drop", "retrain_recommended", "reasons"])

(spark.createDataFrame(trig_pdf)
 .withColumn("computed_at", F.current_timestamp())
 .write.mode("append").option("mergeSchema", "true")
 .saveAsTable(f"{CATALOG}.{SCHEMA}.retraining_triggers"))

display(trig_pdf.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Start the Job (optional)
# MAGIC Runs the pipeline if the `trigger_retrain` widget is `true`.

# COMMAND ----------

severe_flag = bool(trig_pdf.loc[trig_pdf["scenario"] == "severe", "retrain_recommended"].iloc[0])

if severe_flag and TRIGGER_RETRAIN:
    try:
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        jobs = [j for j in w.jobs.list() if j.settings and "credit-default-pipeline" in (j.settings.name or "")]
        if jobs:
            run = w.jobs.run_now(job_id=jobs[0].job_id)
            print(f"Started pipeline job '{jobs[0].settings.name}' (run id {run.run_id})")
        else:
            print("Retraining recommended, but the Job was not found. Run `databricks bundle deploy` first.")
    except Exception as e:
        print(f"Could not start the Job: {str(e)[:300]}")
elif severe_flag:
    print("Retraining recommended for the severe scenario. Set trigger_retrain=true to start the Job automatically.")
else:
    print("No retraining needed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Alert query
# MAGIC Save in the SQL editor, then create an alert on it (row count above 0):
# MAGIC ```sql
# MAGIC SELECT scenario, reasons, computed_at
# MAGIC FROM bank_mlops.credit.retraining_triggers
# MAGIC WHERE retrain_recommended = true
# MAGIC   AND computed_at > current_timestamp() - INTERVAL 1 DAY
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fairness audit
# MAGIC Outcomes by sex and age band at the business threshold.

# COMMAND ----------

test_pdf = gold_pdf[gold_pdf["split"] == "test"].reset_index(drop=True)
test_pdf["score"] = score(test_pdf)
test_pdf["flagged"] = (test_pdf["score"] >= THRESHOLD).astype(int)
test_pdf["sex_label"] = test_pdf["sex"].map({1: "male", 2: "female"})

def group_metrics(g: pd.DataFrame) -> pd.Series:
    """Approval, error and ranking metrics for one group."""
    y, f, s = g[TARGET].astype(int), g["flagged"], g["score"]
    tp, fp = int(((f == 1) & (y == 1)).sum()), int(((f == 1) & (y == 0)).sum())
    fn, tn = int(((f == 0) & (y == 1)).sum()), int(((f == 0) & (y == 0)).sum())
    return pd.Series({
        "n": len(g),
        "actual_default_rate": y.mean(),
        "flag_rate": f.mean(),
        "approval_rate": 1 - f.mean(),
        "tpr": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "auc": roc_auc_score(y, s) if y.nunique() > 1 else np.nan,
    })

# Group metrics and fairness gaps for each attribute
fair_frames = []
for attr in ["sex_label", "age_band"]:
    m = test_pdf.groupby(attr).apply(group_metrics).reset_index().rename(columns={attr: "group"})
    m.insert(0, "attribute", "sex" if attr == "sex_label" else "age_band")
    m["disparate_impact_ratio"] = m["approval_rate"] / m["approval_rate"].max()
    m["tpr_gap_vs_max"] = m["tpr"].max() - m["tpr"]
    m["fpr_gap_vs_min"] = m["fpr"] - m["fpr"].min()
    m["review_flag"] = (m["disparate_impact_ratio"] < DISPARATE_IMPACT_MIN) | (m["tpr_gap_vs_max"] > TPR_GAP_MAX)
    fair_frames.append(m)

fair_pdf = pd.concat(fair_frames, ignore_index=True)
fair_pdf["n"] = fair_pdf["n"].astype(int)

(spark.createDataFrame(fair_pdf)
 .withColumn("computed_at", F.current_timestamp())
 .write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(f"{CATALOG}.{SCHEMA}.fairness_audit"))

display(fair_pdf.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Lineage
# MAGIC Query lineage from system tables, if available.

# COMMAND ----------

try:
    display(spark.sql("""
        SELECT DISTINCT source_table_full_name AS source, target_table_full_name AS target
        FROM system.access.table_lineage
        WHERE target_table_full_name LIKE 'bank_mlops.credit.%'
        ORDER BY target
    """))
except Exception as e:
    print(f"System lineage tables are not available here: {str(e)[:200]}")
    print("Use the Lineage tab in Catalog Explorer instead.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional: Lakehouse Monitoring
# MAGIC Only if the widget is `true`; may be unavailable on Free Edition.

# COMMAND ----------

if CREATE_MONITOR:
    try:
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.service.catalog import MonitorSnapshot
        w = WorkspaceClient()
        w.quality_monitors.create(
            table_name=PREDICTIONS,
            assets_dir=f"/Users/{user}/lakehouse_monitoring/credit",
            output_schema_name=f"{CATALOG}.{SCHEMA}",
            snapshot=MonitorSnapshot())
        print(f"Monitor created on {PREDICTIONS}")
    except Exception as e:
        print("Lakehouse Monitoring is not available in this workspace.")
        print(f"Reason: {str(e)[:300]}")
else:
    print("Skipped (create_lakehouse_monitor = false). The PSI/KS monitoring above is the fallback.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC Output tables.

# COMMAND ----------

print("Drift:     bank_mlops.credit.drift_metrics (PSI and KS per feature and score)")
print("Quality:   bank_mlops.credit.monitoring_metrics (AUC and flag rate per scenario)")
print("Trigger:   bank_mlops.credit.retraining_triggers")
print("Fairness:  bank_mlops.credit.fairness_audit")
display(trig_pdf.round(3))
