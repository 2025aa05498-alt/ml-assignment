from pathlib import Path

import pandas as pd
import pytest

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
METRICS_PATH = ARTIFACT_DIR / "metrics.csv"
EXPECTED_MODELS = {
    "logistic_regression",
    "decision_tree",
    "knn",
    "naive_bayes",
    "random_forest",
    "xgboost",
}


def read_metrics() -> pd.DataFrame:
    if not METRICS_PATH.exists():
        pytest.skip("metrics.csv not found; run `python src/train_models.py` first")
    return pd.read_csv(METRICS_PATH)


def test_all_models_present():
    metrics_df = read_metrics()
    available_models = set(metrics_df["model_name"].str.lower())
    missing = EXPECTED_MODELS - available_models
    if missing:
        pytest.fail(
            "Missing model metrics for: " + ", ".join(sorted(missing)) +
            ". Install `xgboost` and rerun `python src/train_models.py --require-xgboost`."
        )


def test_metric_columns_exist():
    metrics_df = read_metrics()
    required_columns = {"accuracy", "auc", "precision", "recall", "f1", "mcc"}
    assert required_columns.issubset(set(metrics_df.columns)), "metrics.csv missing required columns"
