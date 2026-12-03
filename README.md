# Credit Card Default Prediction on Databricks

A beginner-friendly MLOps project. It predicts which credit card clients are likely to miss next month's payment, and runs the whole process (data, model, checks, monitoring) automatically on Databricks.

**Tools:** Databricks, PySpark, Delta Lake, MLflow, LightGBM, scikit-learn, SHAP

**Data:** [UCI "Default of Credit Card Clients"](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), 30,000 clients from Taiwan (2005).

## The idea in plain English

- A bank wants to know early which clients will not pay.
- We train a model on past clients to give each one a risk score.
- Missing a client who defaults costs more than a false alarm, so we assumed it costs 5 times more and tuned the model to match.
- MLOps means running this like a real team: tracked experiments, automatic checks before a new model goes live, and monitoring afterwards.

## How it works

```
Raw data -> Clean tables -> Train models -> Check -> Score clients -> Monitor
                                              |
                          A new model replaces the current one only if it is better
```

One Databricks Job runs the first four steps automatically. A separate notebook handles monitoring and fairness.

## Results

Measured on 6,001 clients the model had never seen.

| Model | AUC |
|---|---|
| Simple model (logistic regression) | 0.763 |
| **LightGBM (champion)** | **0.791** |

*AUC shows how well a model ranks risky clients above safe ones: 0.5 is guessing, 1.0 is perfect.*

- **Cost:** a tuned cut-off lowered the expected cost from 4,434 to 3,260 (26.5% less) compared with the default 0.5.
- **Trade-off:** the model catches 74% of defaulters but flags 42% of clients, so there are many false alarms. This follows from the 5 to 1 cost assumption.
- **Safety check:** when a retrained model was worse, the automatic gate rejected it and kept the current one.
- **Monitoring:** simulated severe data drift triggered a retrain alert; mild drift did not.
- **Fairness:** no group fell below the common 0.80 rule. Clients aged 50+ are borderline (0.817) and the group is small.
- **Speed (3 million rows):** scoring was 1.9x and tuning 2.1x faster when run in parallel. Spark ML was slower than scikit-learn at this size.

## What is in this repo

| File | What it does |
|---|---|
| `notebooks/data_prep.py` | Cleans the raw CSV into tables and runs 11 quality checks |
| `notebooks/train_model.py` | Trains and tunes models, explains them, registers the best one |
| `notebooks/validate_and_promote.py` | Promotes a new model only if it beats the current one |
| `notebooks/batch_and_serving.py` | Scores all clients; tries a live endpoint |
| `notebooks/scale_experiments.py` | Compares single-machine and parallel speed |
| `notebooks/monitoring_drift_fairness.py` | Drift checks, retrain rule and fairness audit |
| `databricks.yml`, `resources/` | Deploys the pipeline as a Databricks Job |

Screenshots are in the [`screenshots/`](screenshots/) folder.

## Run it yourself

1. Download the UCI Excel file and save it as `data/credit_default.csv`.
2. In the Databricks SQL editor, create the storage:
   ```sql
   CREATE CATALOG IF NOT EXISTS bank_mlops;
   CREATE SCHEMA  IF NOT EXISTS bank_mlops.credit;
   CREATE VOLUME  IF NOT EXISTS bank_mlops.credit.raw;
   ```
3. Upload the file:
   ```bash
   databricks fs cp data/credit_default.csv dbfs:/Volumes/bank_mlops/credit/raw/credit_default.csv
   ```
4. Add this repo to Databricks as a Git folder.
5. Run the notebooks in this order: `data_prep`, `train_model`, `batch_and_serving`, `validate_and_promote`, `scale_experiments`, `monitoring_drift_fairness`.

Or run the first four as one Job:
```bash
databricks bundle deploy -t dev
databricks bundle run credit_default_pipeline -t dev
```

## Good to know

- The data is old and from one country, so this is a demonstration, not a real credit policy.
- The drift tests and the 3 million row data are simulated.
- The 5 to 1 cost ratio is an assumption.
- A live endpoint was not created on Databricks Free Edition. The notebook scores the same request locally instead, and the endpoint code is included but untested here.
