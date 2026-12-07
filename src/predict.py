"""Score customer churn risk with the pipeline exported by the notebook.

Usage
-----
python src/predict.py --input Dataset/IT_customer_churn.csv --output churn_scores.csv

The input CSV must contain the same feature columns as the training data
(everything except the ``Churn`` target). The ``Churn`` column is ignored if present.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "Model" / "best_model.joblib"


def load_model(path: str | Path = DEFAULT_MODEL):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run the notebook first: it saves the "
            "best pipeline to Model/best_model.joblib"
        )
    return joblib.load(path)


def risk_band(probability: float) -> str:
    if probability < 0.30:
        return "low"
    if probability < 0.60:
        return "medium"
    return "high"


def clean_features(features: pd.DataFrame) -> pd.DataFrame:
    """Mirror the notebook's dtype fix: blank numeric strings become NaN.

    The raw CSV stores ``TotalCharges`` as text because 11 rows are empty.
    Without this, the numeric imputer receives strings and fails.
    """
    features = features.copy()
    numeric_like = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    for col in numeric_like:
        if col in features.columns:
            features[col] = pd.to_numeric(features[col], errors="coerce")
    return features


def score(model, features: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Return churn probability, hard prediction, and a risk band per row."""
    features = clean_features(features)
    expected = list(getattr(model, "feature_names_in_", features.columns))
    missing = [c for c in expected if c not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    features = features[expected]
    probability = model.predict_proba(features)[:, 1]

    return pd.DataFrame(
        {
            "churn_probability": probability.round(4),
            "churn_prediction": (probability >= threshold).astype(int),
            "risk_band": [risk_band(p) for p in probability],
        },
        index=features.index,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score churn risk for a CSV of customers.")
    parser.add_argument("--input", required=True, help="CSV with customer features")
    parser.add_argument("--output", default="churn_scores.csv", help="Where to write the scores")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to the .joblib pipeline")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability cutoff for the hard prediction (lower = higher recall)",
    )
    args = parser.parse_args()

    features = pd.read_csv(args.input)
    features = features.drop(columns=["Churn"], errors="ignore")

    model = load_model(args.model)
    scores = score(model, features, threshold=args.threshold)

    result = pd.concat([features, scores], axis=1)
    result.to_csv(args.output, index=False)

    flagged = int(scores["churn_prediction"].sum())
    print(f"Scored {len(scores):,} customers -> {args.output}")
    print(f"Flagged as churn risk: {flagged} ({flagged / len(scores):.1%})")
    print(f"Risk bands: {scores['risk_band'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
