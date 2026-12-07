"""Tests for the batch scoring CLI and the reusable scoring helpers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import (  # noqa: E402
    DEFAULT_MODEL,
    clean_features,
    load_metadata,
    risk_band,
    score,
)


@pytest.fixture(scope="module")
def model():
    return joblib.load(DEFAULT_MODEL)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "Dataset" / "IT_customer_churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


@pytest.fixture(scope="module")
def sample_features(dataset: pd.DataFrame) -> pd.DataFrame:
    return dataset.drop(columns=["Churn"]).head(10)


def test_metadata_threshold_and_bands():
    metadata = load_metadata()
    threshold = metadata["threshold"]["value"]
    assert 0.0 < threshold < 1.0
    assert metadata["risk_bands"]["low_upper"] < metadata["risk_bands"]["medium_upper"]
    assert metadata["test_metrics_at_threshold"]["recall"] > 0.5


def test_score_output_schema(model, sample_features):
    result = score(model, sample_features, threshold=0.405)
    assert list(result.columns) == ["churn_probability", "churn_prediction", "risk_band"]
    assert result["churn_probability"].between(0, 1).all()
    assert set(result["churn_prediction"].unique()) <= {0, 1}
    assert set(result["risk_band"].unique()) <= {"low", "medium", "high"}


def test_prediction_uses_threshold(model, sample_features):
    threshold = 0.55
    result = score(model, sample_features, threshold=threshold)
    expected = (result["churn_probability"] >= threshold).astype(int)
    pd.testing.assert_series_equal(result["churn_prediction"], expected, check_names=False)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_threshold_rejected(model, sample_features, threshold):
    with pytest.raises(ValueError):
        score(model, sample_features, threshold=threshold)


def test_missing_columns_rejected(model, sample_features):
    with pytest.raises(ValueError, match="Missing feature columns"):
        score(model, sample_features.drop(columns=["tenure"]))


def test_clean_features_converts_blank_total_charges():
    raw = pd.DataFrame(
        {
            "SeniorCitizen": [0, 1],
            "tenure": [1, 2],
            "MonthlyCharges": [10.0, 20.0],
            "TotalCharges": ["", "40.5"],
        }
    )
    cleaned = clean_features(raw)
    assert cleaned["TotalCharges"].isna().sum() == 1
    assert cleaned["TotalCharges"].iloc[1] == 40.5


def test_risk_band_boundaries():
    assert risk_band(0.0) == "low"
    assert risk_band(0.2999) == "low"
    assert risk_band(0.30) == "medium"
    assert risk_band(0.5999) == "medium"
    assert risk_band(0.60) == "high"


def test_cli_smoke(tmp_path, dataset):
    input_path = tmp_path / "customers.csv"
    output_path = tmp_path / "scores.csv"
    dataset.head(5).to_csv(input_path, index=False)

    completed = subprocess.run(
        [sys.executable, str(ROOT / "src" / "predict.py"),
         "--input", str(input_path), "--output", str(output_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    result = pd.read_csv(output_path)
    assert len(result) == 5
    assert {"churn_probability", "churn_prediction", "risk_band"} <= set(result.columns)
    assert result["churn_probability"].between(0, 1).all()


def test_cli_rejects_invalid_threshold(tmp_path, sample_features):
    input_path = tmp_path / "customers.csv"
    sample_features.to_csv(input_path, index=False)

    completed = subprocess.run(
        [sys.executable, str(ROOT / "src" / "predict.py"),
         "--input", str(input_path), "--threshold", "1.5"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "between 0 and 1" in completed.stderr


def test_cli_rejects_empty_csv(tmp_path):
    input_path = tmp_path / "empty.csv"
    pd.DataFrame(columns=["customerID", "gender"]).to_csv(input_path, index=False)

    completed = subprocess.run(
        [sys.executable, str(ROOT / "src" / "predict.py"), "--input", str(input_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "No rows found" in (completed.stderr + completed.stdout)
