"""Shared loaders, scoring helpers, and chart builders for the churn dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import (  # noqa: E402
    clean_features,
    load_metadata as _load_metadata,
    load_model as _load_model,
    score,
)

DATA_PATH = ROOT / "Dataset" / "IT_customer_churn.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RANDOM_STATE = 42

BLUE = "#2F6B9A"
RED = "#C44E52"
GREY = "#6B7280"

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLUMNS = [c for c in FEATURE_COLUMNS if c not in NUMERIC_COLUMNS]

INTERNET_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
NO_INTERNET_SERVICE = "No internet service"
NO_PHONE_SERVICE = "No phone service"


def service_combination_issues(features: pd.DataFrame) -> list[str]:
    """Return descriptions of rows that violate the dataset's service rules."""
    issues: list[str] = []
    if features.empty:
        return issues

    internet = features["InternetService"].astype(str)
    no_internet = internet.eq("No")
    for column in INTERNET_ADDON_COLUMNS:
        if column not in features.columns:
            continue
        values = features[column].astype(str)
        invalid = (no_internet & values.ne(NO_INTERNET_SERVICE)) | (
            ~no_internet & ~values.isin(["Yes", "No"])
        )
        for row in features.index[invalid]:
            issues.append(
                f"row {row}: InternetService={internet.loc[row]} but "
                f"{column}={values.loc[row]}"
            )

    phone = features["PhoneService"].astype(str)
    no_phone = phone.eq("No")
    if "MultipleLines" in features.columns:
        values = features["MultipleLines"].astype(str)
        invalid = (no_phone & values.ne(NO_PHONE_SERVICE)) | (
            ~no_phone & ~values.isin(["Yes", "No"])
        )
        for row in features.index[invalid]:
            issues.append(
                f"row {row}: PhoneService={phone.loc[row]} but "
                f"MultipleLines={values.loc[row]}"
            )
    return issues


@st.cache_data(ttl="1h", max_entries=8)
def load_dataset() -> pd.DataFrame:
    """Load the raw dataset and fix TotalCharges dtype like the notebook."""
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


@st.cache_resource(show_spinner=False)
def get_model():
    return _load_model()


@st.cache_data(ttl="1h", max_entries=8)
def get_metadata() -> dict:
    return _load_metadata()


@st.cache_data(ttl="1h", max_entries=32)
def read_report(filename: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / filename)


@st.cache_data(ttl="1h", max_entries=4)
def get_splits():
    """Reproduce the notebook's stratified 80/20 split before preprocessing."""
    df = load_dataset()
    features = df[FEATURE_COLUMNS]
    target = df["Churn"].map({"No": 0, "Yes": 1})
    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )


@st.cache_data(ttl="1h", max_entries=4)
def get_test_probabilities() -> tuple[np.ndarray, np.ndarray]:
    """Return test-set labels and the final model's churn probabilities."""
    _, x_test, _, y_test = get_splits()
    probability = get_model().predict_proba(clean_features(x_test))[:, 1]
    return y_test.to_numpy(), np.asarray(probability)


@st.cache_data(ttl="1h", max_entries=4)
def get_train_frame() -> pd.DataFrame:
    """Return the training split with a convenient numeric ChurnFlag column."""
    x_train, _, y_train, _ = get_splits()
    frame = x_train.copy()
    frame["Churn"] = y_train.map({0: "No", 1: "Yes"}).to_numpy()
    frame["ChurnFlag"] = y_train.to_numpy()
    return frame


def categorical_options(df: pd.DataFrame, column: str) -> list[str]:
    return sorted(df[column].dropna().astype(str).unique().tolist())


def _threshold_counts(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = (probability >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    contacts = tp + fp
    total = len(y_true)

    precision = tp / contacts if contacts else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "contacts": contacts,
        "contact_rate": contacts / total if total else 0.0,
        "support": total,
    }


def threshold_metrics(y_true, probability, threshold: float) -> dict:
    """Classification metrics for a probability cutoff on a labelled set."""
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    metrics = _threshold_counts(y_true, probability, threshold)
    metrics["roc_auc"] = float(roc_auc_score(y_true, probability))
    return metrics


def simulate_economics(
    metrics: dict,
    customer_value: float,
    contact_cost: float,
    success_rate: float,
) -> dict:
    """Illustrative retention economics for a fixed set of predictions."""
    saved = metrics["tp"] * success_rate
    value_retained = saved * customer_value
    campaign_cost = metrics["contacts"] * contact_cost
    return {
        "saved": float(saved),
        "value_retained": float(value_retained),
        "campaign_cost": float(campaign_cost),
        "net_benefit": float(value_retained - campaign_cost),
    }


def net_benefit_curve(
    y_true,
    probability,
    customer_value: float,
    contact_cost: float,
    success_rate: float,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Net benefit across a grid of decision thresholds."""
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    rows = []
    for threshold in thresholds:
        counts = _threshold_counts(y_true, probability, float(threshold))
        economics = simulate_economics(counts, customer_value, contact_cost, success_rate)
        rows.append(
            {
                "threshold": round(float(threshold), 3),
                "net_benefit": economics["net_benefit"],
                "recall": counts["recall"],
                "precision": counts["precision"],
                "contacts": counts["contacts"],
                "contact_rate": counts["contact_rate"],
            }
        )
    return pd.DataFrame(rows)


def confusion_chart(metrics: dict):
    """Altair heatmap for a 2x2 confusion matrix."""
    import altair as alt

    frame = pd.DataFrame(
        [
            {"actual": "No churn", "predicted": "No churn", "count": metrics["tn"]},
            {"actual": "No churn", "predicted": "Churn", "count": metrics["fp"]},
            {"actual": "Churn", "predicted": "No churn", "count": metrics["fn"]},
            {"actual": "Churn", "predicted": "Churn", "count": metrics["tp"]},
        ]
    )
    base = alt.Chart(frame).encode(
        x=alt.X(
            "predicted:N",
            title="Predicted",
            sort=["No churn", "Churn"],
            axis=alt.Axis(labelAngle=0),
        ),
        y=alt.Y("actual:N", title="Actual", sort=["No churn", "Churn"]),
    )
    largest = max(metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"], 1)
    rect = base.mark_rect(cornerRadius=4, stroke="white", strokeWidth=2).encode(
        color=alt.Color("count:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=[
            alt.Tooltip("actual:N", title="Actual"),
            alt.Tooltip("predicted:N", title="Predicted"),
            alt.Tooltip("count:Q", format=","),
        ],
    )
    text = base.mark_text(fontSize=18, fontWeight="bold").encode(
        text=alt.Text("count:Q", format=","),
        color=alt.condition(
            alt.datum.count > largest / 2,
            alt.value("white"),
            alt.value("#1F2937"),
        ),
    )
    return (rect + text).properties(height=260)


__all__ = [
    "APP_DIR",
    "BLUE",
    "CATEGORICAL_COLUMNS",
    "DATA_PATH",
    "FEATURE_COLUMNS",
    "FIGURES_DIR",
    "GREY",
    "INTERNET_ADDON_COLUMNS",
    "NO_INTERNET_SERVICE",
    "NO_PHONE_SERVICE",
    "NUMERIC_COLUMNS",
    "RANDOM_STATE",
    "RED",
    "REPORTS_DIR",
    "ROOT",
    "categorical_options",
    "clean_features",
    "confusion_chart",
    "get_metadata",
    "get_model",
    "get_splits",
    "get_test_probabilities",
    "get_train_frame",
    "load_dataset",
    "net_benefit_curve",
    "read_report",
    "score",
    "service_combination_issues",
    "simulate_economics",
    "threshold_metrics",
]
