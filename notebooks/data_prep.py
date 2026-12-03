# Databricks notebook source
# MAGIC %md
# MAGIC # Data Preparation
# MAGIC Raw CSV to Bronze, Silver and Gold Delta tables with quality checks and a train/test split.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration
# MAGIC Table names and settings.

# COMMAND ----------

import re
import builtins
from functools import reduce
from pyspark.sql import Column
from pyspark.sql import functions as F
from pyspark.sql.window import Window

CATALOG = "bank_mlops"
SCHEMA = "credit"
RAW_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/raw/credit_default.csv"

BRONZE = f"{CATALOG}.{SCHEMA}.bronze_clients"
SILVER = f"{CATALOG}.{SCHEMA}.silver_clients"
GOLD = f"{CATALOG}.{SCHEMA}.gold_features"
DQ_TABLE = f"{CATALOG}.{SCHEMA}.dq_results"

TARGET = "default_next_month"
SPLIT_SEED = 42
TRAIN_FRACTION = 0.8
EXPECTED_ROWS = 30_000
N_MONTHS = 6
MIN_AGE, MAX_AGE = 18, 100
PAY_STATUS_MIN, PAY_STATUS_MAX = -2, 9

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"Using {CATALOG}.{SCHEMA}; reading {RAW_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze
# MAGIC Load the raw CSV with clean column names.

# COMMAND ----------

def to_snake(name: str) -> str:
    """Convert a column name to snake_case."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()

raw = (spark.read
       .option("header", True)
       .option("inferSchema", True)
       .csv(RAW_PATH))

renamed = raw.toDF(*[to_snake(c) for c in raw.columns])

# pay_0 is the most recent month's repayment status
rename_map = {"id": "client_id", "pay_0": "pay_1", "default_payment_next_month": TARGET}
for old, new in rename_map.items():
    if old in renamed.columns:
        renamed = renamed.withColumnRenamed(old, new)

# Add audit columns
bronze_df = (renamed
             .withColumn("_ingested_at", F.current_timestamp())
             .withColumn("_source_file", F.col("_metadata.file_path")))

(bronze_df.write
 .mode("overwrite")
 .option("overwriteSchema", "true")
 .saveAsTable(BRONZE))

print(f"Bronze rows: {spark.table(BRONZE).count():,}")
display(spark.table(BRONZE).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver
# MAGIC Fix types and undocumented codes, remove duplicates.

# COMMAND ----------

bronze = spark.table(BRONZE)

pay_cols = [f"pay_{i}" for i in range(1, N_MONTHS + 1)]
bill_cols = [f"bill_amt{i}" for i in range(1, N_MONTHS + 1)]
pay_amt_cols = [f"pay_amt{i}" for i in range(1, N_MONTHS + 1)]

int_cols = ["client_id", "sex", "education", "marriage", "age", TARGET] + pay_cols
dbl_cols = ["limit_bal"] + bill_cols + pay_amt_cols

# Cast columns to int or double
silver_df = bronze
for c in int_cols:
    silver_df = silver_df.withColumn(c, F.col(c).cast("int"))
for c in dbl_cols:
    silver_df = silver_df.withColumn(c, F.col(c).cast("double"))

# Fix undocumented codes, remove duplicates
silver_df = (silver_df
             .withColumn("education", F.when(F.col("education").isin(0, 5, 6), 4).otherwise(F.col("education")))
             .withColumn("marriage", F.when(F.col("marriage") == 0, 3).otherwise(F.col("marriage")))
             .dropDuplicates(["client_id"])
             .select("client_id", "limit_bal", "sex", "education", "marriage", "age",
                     *pay_cols, *bill_cols, *pay_amt_cols, TARGET)
             .withColumn("_processed_at", F.current_timestamp()))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Data quality checks
# MAGIC Fail the notebook if any rule is broken.

# COMMAND ----------

def violations(cond: Column) -> Column:
    """Count the rows where `cond` is true."""
    return F.sum(F.when(cond, 1).otherwise(0))

all_feature_cols = ["client_id", "limit_bal", "sex", "education", "marriage", "age",
                    *pay_cols, *bill_cols, *pay_amt_cols, TARGET]

null_expr = reduce(lambda a, b: a | b, [F.col(c).isNull() for c in all_feature_cols])

# One pass counts the rows that break each rule
checks = silver_df.agg(
    F.count("*").alias("total_rows"),
    F.countDistinct("client_id").alias("distinct_ids"),
    violations(null_expr).alias("rows_with_nulls"),
    violations(~F.col("sex").isin(1, 2)).alias("bad_sex"),
    violations(~F.col("education").isin(1, 2, 3, 4)).alias("bad_education"),
    violations(~F.col("marriage").isin(1, 2, 3)).alias("bad_marriage"),
    violations((F.col("age") < MIN_AGE) | (F.col("age") > MAX_AGE)).alias("bad_age"),
    violations(F.col("limit_bal") <= 0).alias("bad_limit"),
    violations(~F.col(TARGET).isin(0, 1)).alias("bad_target"),
    violations(reduce(lambda a, b: a | b, [(F.col(c) < PAY_STATUS_MIN) | (F.col(c) > PAY_STATUS_MAX) for c in pay_cols])).alias("bad_pay_status"),
    violations(reduce(lambda a, b: a | b, [F.col(c) < 0 for c in pay_amt_cols])).alias("negative_payments"),
).collect()[0].asDict()

dq_rules = [
    (f"row_count_is_{EXPECTED_ROWS}", checks["total_rows"] == EXPECTED_ROWS),
    ("client_id_unique",         checks["distinct_ids"] == checks["total_rows"]),
    ("no_nulls",                 checks["rows_with_nulls"] == 0),
    ("sex_in_1_2",               checks["bad_sex"] == 0),
    ("education_in_1_4",         checks["bad_education"] == 0),
    ("marriage_in_1_3",          checks["bad_marriage"] == 0),
    (f"age_between_{MIN_AGE}_{MAX_AGE}", checks["bad_age"] == 0),
    ("limit_bal_positive",       checks["bad_limit"] == 0),
    ("target_binary",            checks["bad_target"] == 0),
    ("pay_status_in_range",      checks["bad_pay_status"] == 0),
    ("payment_amounts_nonneg",   checks["negative_payments"] == 0),
]

# Save the rule results
dq_df = spark.createDataFrame(
    [(name, bool(ok), str(checks)) for name, ok in dq_rules],
    "rule STRING, passed BOOLEAN, raw_metrics STRING",
).withColumn("checked_at", F.current_timestamp())

dq_df.write.mode("overwrite").saveAsTable(DQ_TABLE)
display(dq_df.select("rule", "passed", "checked_at"))

failed = [name for name, ok in dq_rules if not ok]
if failed:
    raise ValueError(f"Data quality checks failed: {failed}")
print("All data quality checks passed")

# COMMAND ----------

(silver_df.write
 .mode("overwrite")
 .option("overwriteSchema", "true")
 .saveAsTable(SILVER))

print(f"Silver rows: {spark.table(SILVER).count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold
# MAGIC Features and a stratified train/test split. `sex` and `age_band` are for fairness checks only, not model inputs.

# COMMAND ----------

silver = spark.table(SILVER)

total_bill = builtins.sum([F.greatest(F.col(c), F.lit(0.0)) for c in bill_cols])
total_paid = builtins.sum([F.col(c) for c in pay_amt_cols])
safe_limit = F.greatest(F.col("limit_bal"), F.lit(1.0))

# Behavioural features: utilisation, repayment ratio, delays
features = (silver
    .withColumn("avg_bill", builtins.sum([F.col(c) for c in bill_cols]) / N_MONTHS)
    .withColumn("avg_pay_amt", total_paid / N_MONTHS)
    .withColumn("util_ratio", F.col("bill_amt1") / safe_limit)
    .withColumn("avg_util_ratio", F.col("avg_bill") / safe_limit)
    .withColumn("pay_to_bill_ratio", total_paid / F.greatest(total_bill, F.lit(1.0)))
    .withColumn("avg_delay", builtins.sum([F.col(c) for c in pay_cols]) / N_MONTHS)
    .withColumn("max_delay", F.greatest(*[F.col(c) for c in pay_cols]))
    .withColumn("months_delayed", builtins.sum([F.when(F.col(c) > 0, 1).otherwise(0) for c in pay_cols]))
    .withColumn("bill_trend", (F.col("bill_amt1") - F.col("bill_amt6")) / safe_limit)
    .withColumn("age_band",
                F.when(F.col("age") < 30, "21-29")
                 .when(F.col("age") < 40, "30-39")
                 .when(F.col("age") < 50, "40-49")
                 .otherwise("50+"))
    .drop("_processed_at"))

# Rank rows randomly within each class; first 80% -> train
class_window = Window.partitionBy(TARGET).orderBy(F.rand(SPLIT_SEED))
gold_df = (features
           .withColumn("_pct", F.percent_rank().over(class_window))
           .withColumn("split", F.when(F.col("_pct") < TRAIN_FRACTION, "train").otherwise("test"))
           .drop("_pct"))

(gold_df.write
 .mode("overwrite")
 .option("overwriteSchema", "true")
 .saveAsTable(GOLD))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Split check
# MAGIC The default rate should match in train and test.

# COMMAND ----------

gold = spark.table(GOLD)
display(gold.groupBy("split")
        .agg(F.count("*").alias("rows"),
             F.round(F.avg(TARGET), 4).alias("default_rate"))
        .orderBy("split"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature table
# MAGIC Primary key and table descriptions.

# COMMAND ----------

spark.sql(f"ALTER TABLE {GOLD} ALTER COLUMN client_id SET NOT NULL")
try:
    spark.sql(f"ALTER TABLE {GOLD} ADD CONSTRAINT gold_features_pk PRIMARY KEY (client_id)")
except Exception as e:
    print(f"Primary key already exists or could not be added: {str(e)[:200]}")

spark.sql(f"COMMENT ON TABLE {BRONZE} IS 'Raw UCI credit card default data, column names standardised only'")
spark.sql(f"COMMENT ON TABLE {SILVER} IS 'Cleaned and typed client records, passed data quality checks'")
spark.sql(f"COMMENT ON TABLE {GOLD} IS 'Model-ready features with stratified train/test split (seed 42). Primary key: client_id'")
spark.sql(f"COMMENT ON COLUMN {GOLD}.split IS 'train or test, stratified on default_next_month'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Delta time travel
# MAGIC Table history and an older version.

# COMMAND ----------

display(spark.sql(f"DESCRIBE HISTORY {GOLD}").select("version", "timestamp", "operation", "operationMetrics"))

# COMMAND ----------

v0 = spark.read.option("versionAsOf", 0).table(GOLD)
print(f"Rows in gold_features at version 0: {v0.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC Row and column counts.

# COMMAND ----------

for t in [BRONZE, SILVER, GOLD]:
    print(f"{t:45s} rows={spark.table(t).count():>7,}  cols={len(spark.table(t).columns)}")
