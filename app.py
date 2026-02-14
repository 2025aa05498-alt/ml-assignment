import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from joblib import load
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

DATA_PATH = Path("data/breast-cancer-wisconsin-data.csv")
ARTIFACT_DIR = Path("artifacts")
MODEL_DIR = Path("model")
TARGET_COL = "diagnosis"
ID_COLS = ["id"]
LABEL_MAP_PATH = ARTIFACT_DIR / "label_map.json"
FEATURE_PATH = ARTIFACT_DIR / "feature_columns.json"
TEST_SPLIT_PATH = ARTIFACT_DIR / "test_split.csv"
METRICS_PATH = ARTIFACT_DIR / "metrics.csv"


@st.cache_data(show_spinner=False)
def load_label_map() -> Dict[int, str]:
    if LABEL_MAP_PATH.exists():
        with LABEL_MAP_PATH.open("r", encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}
    return {1: "Malignant", 0: "Benign"}


@st.cache_data(show_spinner=False)
def load_feature_columns() -> List[str]:
    if FEATURE_PATH.exists():
        with FEATURE_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    df = pd.read_csv(DATA_PATH)
    cols = [col for col in df.columns if col not in ID_COLS + [TARGET_COL]]
    return cols


@st.cache_data(show_spinner=False)
def load_base_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[col for col in df.columns if col.lower().startswith("unnamed")], errors="ignore")
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> pd.DataFrame:
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_test_split() -> pd.DataFrame:
    if TEST_SPLIT_PATH.exists():
        return pd.read_csv(TEST_SPLIT_PATH)
    df = load_base_dataset()
    return df.sample(n=min(100, len(df)), random_state=42)


def _patch_model_compatibility(model: object) -> object:
    """Backfill attributes missing from models serialized with newer sklearn versions."""
    estimator = getattr(model, "named_steps", {}).get("model", model)
    if isinstance(estimator, LogisticRegression) and not hasattr(estimator, "multi_class"):
        # sklearn 1.6 expects this attribute during predict_proba for older/newer pickles.
        estimator.multi_class = "auto"
    return model


@st.cache_resource(show_spinner=False)
def load_models() -> Dict[str, object]:
    models = {}
    for model_path in MODEL_DIR.glob("*.joblib"):
        loaded_model = load(model_path)
        models[model_path.stem] = _patch_model_compatibility(loaded_model)
    return models


def compute_dataset_stats(df: pd.DataFrame) -> Dict[str, float]:
    total = len(df)
    malignant = int((df[TARGET_COL] == "M").sum()) if df[TARGET_COL].dtype == object else int((df[TARGET_COL] == 1).sum())
    benign = total - malignant
    malignant_ratio = malignant / total if total else 0
    return {
        "total": total,
        "malignant": malignant,
        "benign": benign,
        "malignant_ratio": malignant_ratio,
    }


def preprocess_frame(df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
    working = df.copy()
    for col in ID_COLS:
        if col in working.columns:
            working = working.drop(columns=col)
    if TARGET_COL in working.columns:
        working[TARGET_COL] = working[TARGET_COL].replace({"M": 1, "B": 0})
    missing = [col for col in feature_columns if col not in working.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return working


def plot_confusion_matrix(cm: np.ndarray, labels: List[str]) -> None:
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        text_auto=True,
        aspect="equal",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)


def plot_roc_curve(roc_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    if roc_data is None:
        st.info("ROC curve requires probability outputs; unavailable for this model.")
        return
    fpr, tpr, _ = roc_data
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash")))
    fig.update_layout(
        title="Receiver Operating Characteristic",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_feature_importance(model_name: str, feature_columns: List[str], models: Dict[str, object]) -> None:
    model_pipeline = models.get(model_name)
    if model_pipeline is None:
        st.warning("Selected model not loaded.")
        return
    estimator = getattr(model_pipeline, "named_steps", {}).get("model", model_pipeline)
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        data = (
            pd.DataFrame({"feature": feature_columns, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(10)
        )
        fig = px.bar(data, x="importance", y="feature", orientation="h", title="Top Feature Importances")
        fig.update_layout(yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Feature importance is only available for tree-based models in this dashboard.")


def apply_custom_theme() -> None:
    st.markdown(
        """
        <style>
        .main {background-color: #f8fbff;}
        .stMetric {background: #fff; border-radius: 8px; padding: 8px;}
        .block-container {padding-top: 1.5rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="Breast Cancer Classifiers", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")
apply_custom_theme()
st.title("Breast Cancer Classification Playground")
st.write(
    "Interactive dashboard to compare six ML classifiers trained on the Kaggle Breast Cancer Wisconsin dataset."
)

label_map = load_label_map()
feature_columns = load_feature_columns()
metrics_df = load_metrics()
models = load_models()
base_df = load_base_dataset()
dataset_stats = compute_dataset_stats(base_df)

with st.sidebar:
    st.header("Controls")
    st.markdown("Upload optional CSV, tweak threshold, and choose which model to inspect.")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV (same schema)",
    type="csv",
    help="Include the diagnosis column to compute metrics.",
)

if uploaded_file is not None:
    user_df = pd.read_csv(uploaded_file)
    st.sidebar.success(f"Loaded {len(user_df)} rows from uploaded file.")
else:
    user_df = load_test_split()
    st.sidebar.info("Using the held-out test split from training. Upload a CSV to override.")

available_models = sorted(models.keys())
if not available_models:
    st.error("No serialized models found in the `model/` directory.")
    st.stop()

model_name = st.sidebar.selectbox("Select model", available_models)
selected_model = models[model_name]
threshold = st.sidebar.slider("Decision threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)

try:
    processed_df = preprocess_frame(user_df, feature_columns)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

feature_data = processed_df[feature_columns]
probas = None
if hasattr(selected_model, "predict_proba"):
    probas = selected_model.predict_proba(feature_data)
    if probas.ndim == 2 and probas.shape[1] == 2:
        predictions = (probas[:, 1] >= threshold).astype(int)
        processed_df["prediction_proba"] = probas[:, 1]
    else:
        predictions = selected_model.predict(feature_data)
else:
    predictions = selected_model.predict(feature_data)

processed_df["prediction"] = predictions
processed_df["prediction_label"] = processed_df["prediction"].map(label_map)

default_preview_cols = [TARGET_COL] + feature_columns[:4]
top_cols = [col for col in default_preview_cols if col in processed_df.columns]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", f"{dataset_stats['total']}")
col2.metric("Malignant", f"{dataset_stats['malignant']}")
col3.metric("Benign", f"{dataset_stats['benign']}")
col4.metric("Malignant %", f"{dataset_stats['malignant_ratio']*100:.1f}%")

st.subheader("Dataset Snapshot")
st.dataframe(base_df[default_preview_cols].head())
st.caption(f"Total records: {len(base_df)} · Features used: {len(feature_columns)}")

st.subheader("Trained Model Leaderboard")
if metrics_df.empty:
    st.info("Metrics file not found. Run `python src/train_models.py` first.")
else:
    st.dataframe(metrics_df, use_container_width=True)

st.subheader("Predictions Preview")
preview_cols = ["prediction_label"] + feature_columns[:3]
st.dataframe(processed_df[[col for col in preview_cols if col in processed_df.columns]].head())

if TARGET_COL in processed_df.columns:
    y_true = processed_df[TARGET_COL].astype(int)
    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)

    st.markdown("### Evaluation on Provided Data")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Accuracy", f"{accuracy:.3f}")
    metric_cols[1].metric("Precision", f"{precision:.3f}")
    metric_cols[2].metric("Recall", f"{recall:.3f}")
    metric_cols[3].metric("F1 Score", f"{f1:.3f}")

    cm = confusion_matrix(y_true, predictions)
    roc_data = None
    if probas is not None and probas.ndim == 2 and probas.shape[1] == 2:
        roc_data = roc_curve(y_true, probas[:, 1])

    tab_confusion, tab_roc = st.tabs(["Confusion Matrix", "ROC Curve"])
    with tab_confusion:
        plot_confusion_matrix(cm, [label_map[0], label_map[1]])
    with tab_roc:
        plot_roc_curve(roc_data)
else:
    st.warning("Diagnosis column missing — showing predictions only.")

st.download_button(
    label="Download Predictions (CSV)",
    data=processed_df.to_csv(index=False).encode("utf-8"),
    file_name=f"predictions_{model_name}.csv",
    mime="text/csv",
)

st.markdown("### Model Insights & Notes")
if metrics_df.empty:
    st.info("Train the models to unlock insights.")
else:
    best_model = metrics_df.sort_values("mcc", ascending=False).iloc[0]
    st.markdown(
        f"- **Best MCC**: `{best_model['model_name']}` at {best_model['mcc']:.3f} (balanced performance).\n"
        "- Ensemble models (Random Forest/XGBoost) typically dominate due to variance reduction.\n"
        "- Linear/logistic baselines remain competitive with near-perfect AUC, validating the dataset's linear separability."
    )

with st.expander("Feature Importance (tree-based models)"):
    render_feature_importance(model_name, feature_columns, models)
