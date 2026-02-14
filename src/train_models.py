"""Training pipeline for Breast Cancer Wisconsin dataset."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

try:  # pragma: no cover - optional dependency
    from xgboost import XGBClassifier  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None

DATA_PATH = Path("data/breast-cancer-wisconsin-data.csv")
ARTIFACT_DIR = Path("artifacts")
MODEL_DIR = Path("model")
TARGET_COL = "diagnosis"
ID_COLS = ["id"]
DEFAULT_TEST_SIZE = 0.2
RANDOM_STATE = 42
LABEL_MAP = {1: "Malignant", 0: "Benign"}


@dataclass
class ModelMetric:
    model_name: str
    accuracy: float
    auc: float
    precision: float
    recall: float
    f1: float
    mcc: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")
    df = pd.read_csv(path)
    df = df.drop(columns=[col for col in df.columns if col.lower().startswith("unnamed")], errors="ignore")
    df[TARGET_COL] = df[TARGET_COL].map({"M": 1, "B": 0})
    return df


def standardize_pipeline(model) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def no_scale_pipeline(model) -> Pipeline:
    return Pipeline([("model", model)])


def build_model_pipelines(require_xgboost: bool) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {
        "logistic_regression": standardize_pipeline(
            LogisticRegression(max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)
        ),
        "decision_tree": no_scale_pipeline(
            DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE)
        ),
        "knn": standardize_pipeline(
            KNeighborsClassifier(n_neighbors=7)
        ),
        "naive_bayes": standardize_pipeline(GaussianNB()),
        "random_forest": no_scale_pipeline(
            RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                min_samples_split=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
    }

    if XGBClassifier is None:
        message = (
            "xgboost is not installed. Install it with `pip install xgboost` "
            "to enable the XGBoost model."
        )
        if require_xgboost:
            raise ModuleNotFoundError(message)
        print(f"[WARN] {message}")
    else:
        models["xgboost"] = no_scale_pipeline(
            XGBClassifier(
                n_estimators=500,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                use_label_encoder=False,
            )
        )
    return models


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[ModelMetric, np.ndarray]:
    y_pred = pipeline.predict(X_test)
    auc = float("nan")
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)
        if y_proba.ndim == 2 and y_proba.shape[1] == 2:
            auc = roc_auc_score(y_test, y_proba[:, 1])
        else:
            auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")

    metric = ModelMetric(
        model_name=name,
        accuracy=accuracy_score(y_test, y_pred),
        auc=auc,
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        mcc=matthews_corrcoef(y_test, y_pred),
    )
    cm = confusion_matrix(y_test, y_pred)
    return metric, cm


def persist_metadata(feature_columns: List[str], test_frame: pd.DataFrame) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACT_DIR / "feature_columns.json").open("w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=2)
    test_frame.to_csv(ARTIFACT_DIR / "test_split.csv", index=False)
    with (ARTIFACT_DIR / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2)


def persist_metrics(metrics: List[ModelMetric], confusion_matrices: Dict[str, np.ndarray]) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame([metric.to_dict() for metric in metrics])
    metrics_df.sort_values(by="model_name").to_csv(ARTIFACT_DIR / "metrics.csv", index=False)
    with (ARTIFACT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump([metric.to_dict() for metric in metrics], f, indent=2)

    for name, matrix in confusion_matrices.items():
        np.savetxt(ARTIFACT_DIR / f"confusion_matrix_{name}.csv", matrix, delimiter=",", fmt="%d")


def train(test_size: float, require_xgboost: bool) -> None:
    df = load_dataset(DATA_PATH)
    feature_columns = [col for col in df.columns if col not in ID_COLS + [TARGET_COL]]
    X = df[feature_columns]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = build_model_pipelines(require_xgboost)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    metrics: List[ModelMetric] = []
    confusion_matrices: Dict[str, np.ndarray] = {}

    for name, pipeline in models.items():
        print(f"[INFO] Training {name}...")
        pipeline.fit(X_train, y_train)
        metric, cm = evaluate_model(name, pipeline, X_test, y_test)
        metrics.append(metric)
        confusion_matrices[name] = cm
        dump(pipeline, MODEL_DIR / f"{name}.joblib")
        print(f"[INFO] {name} metrics: {metric}")

    persist_metrics(metrics, confusion_matrices)
    test_frame = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)
    persist_metadata(feature_columns, test_frame)
    print(f"[INFO] Saved metrics to {ARTIFACT_DIR.resolve()} and models to {MODEL_DIR.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multiple classifiers on the breast cancer dataset")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE, help="Test split size (default: 0.2)")
    parser.add_argument(
        "--require-xgboost",
        action="store_true",
        help="Fail if xgboost is unavailable instead of skipping the model",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(test_size=args.test_size, require_xgboost=args.require_xgboost)
