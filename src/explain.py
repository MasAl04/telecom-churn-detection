"""Explain the churn model with permutation importance and SHAP.

Usage
-----
python src/explain.py

Outputs
-------
reports/permutation_importance.csv
reports/shap_feature_importance.csv
reports/figures/10_permutation_importance.png
reports/figures/11_shap_beeswarm.png
reports/figures/12_shap_feature_importance.png

Permutation importance measures how much test ROC AUC drops when a raw feature is
shuffled. SHAP values explain individual predictions and are aggregated back to
the original feature groups (one-hot columns are summed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "Model" / "best_model.joblib"
DEFAULT_DATA = PROJECT_ROOT / "Dataset" / "IT_customer_churn.csv"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
RANDOM_STATE = 42


def load_test_split(data_path: Path):
    df = pd.read_csv(data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})
    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )


def original_feature(encoded_name: str, columns: list[str]) -> str:
    """Map an encoded column (``num__tenure``) back to its raw feature."""
    name = encoded_name.split("__", 1)[-1]
    for column in sorted(columns, key=len, reverse=True):
        if name == column or name.startswith(f"{column}_"):
            return column
    return name


def plot_permutation(table: pd.DataFrame, path: Path) -> None:
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color="#4C72B0",
        alpha=0.85,
    )
    ax.set_xlabel("Drop in ROC AUC when the feature is shuffled")
    ax.set_title("Permutation importance (test set, 10 repeats)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain the churn pipeline.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", default=str(REPORTS))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(args.model)
    X_train, X_test, y_train, y_test = load_test_split(Path(args.data))
    columns = list(X_test.columns)

    # --- Permutation importance on raw features -----------------------------
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    permutation = pd.DataFrame(
        {
            "feature": columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    permutation.to_csv(output_dir / "permutation_importance.csv", index=False)
    plot_permutation(permutation, figures_dir / "10_permutation_importance.png")

    # --- SHAP on the transformed feature space ------------------------------
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    transformed_df = pd.DataFrame(transformed, columns=feature_names, index=X_test.index)

    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(transformed_df, check_additivity=False)

    plt.figure()
    shap.summary_plot(
        explanation,
        transformed_df,
        max_display=15,
        show=False,
        plot_size=(10, 7),
    )
    plt.title("SHAP beeswarm — top 15 encoded features")
    plt.tight_layout()
    plt.savefig(figures_dir / "11_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Aggregate one-hot contributions back to the original columns.
    values = np.asarray(explanation.values)
    if values.ndim == 3:  # some explainers return (rows, features, classes)
        values = values[:, :, 1]
    mapping = [original_feature(name, columns) for name in feature_names]
    aggregated = pd.DataFrame(values, columns=mapping, index=X_test.index)
    aggregated = aggregated.T.groupby(level=0).sum().T

    shap_table = pd.DataFrame(
        {
            "feature": aggregated.columns,
            "mean_abs_shap": aggregated.abs().mean().values,
            "mean_shap": aggregated.mean().values,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_table.to_csv(output_dir / "shap_feature_importance.csv", index=False)

    top = shap_table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#DD8452", alpha=0.9)
    ax.set_xlabel("Mean |SHAP value| (average impact on churn log-odds)")
    ax.set_title("SHAP feature importance — aggregated to raw features")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "12_shap_feature_importance.png", dpi=150)
    plt.close(fig)

    print("Permutation importance (top 10):")
    print(permutation.head(10).to_string(index=False))
    print("\nSHAP importance (top 10):")
    print(shap_table.head(10).to_string(index=False))
    print(f"\nSaved outputs to {output_dir}")


if __name__ == "__main__":
    main()
