import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

from churn_utils import (
    BLUE,
    FIGURES_DIR,
    GREY,
    RED,
    confusion_chart,
    get_metadata,
    get_test_probabilities,
    read_report,
    threshold_metrics,
)

metadata = get_metadata()
tuned_threshold = float(metadata["threshold"]["value"])
y_true, probability = get_test_probabilities()

with st.container(border=True):
    st.subheader("Test-set metrics at a chosen threshold")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=tuned_threshold,
        step=0.001,
        format="%.3f",
        key="perf_threshold",
        help="Default is the tuned threshold selected on out-of-fold predictions.",
    )
    st.caption(
        f"Tuned threshold: **{tuned_threshold:.3f}** · selected on 5-fold out-of-fold "
        "predictions with a 40% contact-capacity limit, never on the test set."
    )
    if abs(threshold - tuned_threshold) > 1e-9:
        st.caption(
            "You are viewing a what-if threshold on the test set; the official "
            "metrics in `Model/model_metadata.json` use the tuned threshold."
        )

metrics = threshold_metrics(y_true, probability, threshold)

with st.container(horizontal=True):
    st.metric("Accuracy", f"{metrics['accuracy']:.1%}", border=True)
    st.metric("Precision", f"{metrics['precision']:.1%}", border=True)
    st.metric("Recall", f"{metrics['recall']:.1%}", border=True)
    st.metric("F1", f"{metrics['f1']:.3f}", border=True)
    st.metric("ROC AUC", f"{metrics['roc_auc']:.3f}", border=True)

left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.subheader("Confusion matrix on test set")
        st.altair_chart(confusion_chart(metrics))
        st.caption(
            f"Threshold {threshold:.3f}: {metrics['contacts']:,} customers contacted "
            f"({metrics['contact_rate']:.1%} of the test base), "
            f"{metrics['tp']} churners caught, {metrics['fn']} missed."
        )

with right:
    with st.container(border=True):
        st.subheader("ROC curve")
        fpr, tpr, _ = roc_curve(y_true, probability)
        roc_frame = pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr})
        roc_line = (
            alt.Chart(roc_frame)
            .mark_line(color=BLUE, strokeWidth=2)
            .encode(
                x=alt.X("False positive rate:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("True positive rate:Q", scale=alt.Scale(domain=[0, 1])),
            )
        )
        diagonal = (
            alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
            .mark_line(strokeDash=[5, 5], color=GREY)
            .encode(x="x:Q", y="y:Q")
        )
        st.altair_chart(
            (roc_line + diagonal)
            .properties(height=260)
            .resolve_scale(x="shared", y="shared")
        )
        st.caption(f"ROC AUC {metrics['roc_auc']:.3f} on the {len(y_true):,}-row test set.")

st.subheader("Experiment results")
st.caption(
    "16 combinations = 4 models × 4 resampling strategies. Tables are ranked by F1 "
    "with the default 0.5 cutoff; the final model uses the tuned threshold above."
)
view = st.segmented_control(
    "Results table",
    ["Cross-validation", "Test set", "Resampling summary"],
    default="Cross-validation",
    key="results_view",
) or "Cross-validation"

rate_columns = ["CV_Accuracy", "CV_Precision", "CV_Recall", "CV_F1", "CV_ROC_AUC"]
test_rate_columns = [
    "Test_Accuracy",
    "Test_Precision",
    "Test_Recall",
    "Test_F1",
    "Test_ROC_AUC",
]


def table_config(columns: list[str]) -> dict:
    config = {}
    for column in columns:
        if column.endswith("_F1"):
            config[column] = st.column_config.ProgressColumn(
                column.replace("_", " "), min_value=0, max_value=1, format="%.4f"
            )
        else:
            config[column] = st.column_config.NumberColumn(
                column.replace("_", " "), format="%.4f"
            )
    return config


if view == "Cross-validation":
    cv_frame = read_report("cv_results_top10.csv")
    st.dataframe(cv_frame, hide_index=True, column_config=table_config(rate_columns))
elif view == "Test set":
    test_frame = read_report("test_results_top10.csv")
    st.dataframe(
        test_frame, hide_index=True, column_config=table_config(test_rate_columns)
    )
else:
    summary_frame = read_report("resampling_summary.csv")
    st.dataframe(
        summary_frame, hide_index=True, column_config=table_config(test_rate_columns)
    )

st.subheader("Diagnostics & explainability")
section = st.segmented_control(
    "View",
    ["Diagnostics", "Explainability"],
    default="Diagnostics",
    key="diagnostics_view",
) or "Diagnostics"

if section == "Diagnostics":
    chart_name = st.segmented_control(
        "Notebook chart",
        ["Test F1 heatmap", "ROC curves", "Recall vs precision"],
        default="Test F1 heatmap",
        key="diagnostic_chart",
    ) or "Test F1 heatmap"
    diagnostic_charts = {
        "Test F1 heatmap": (
            "06_test_f1_heatmap.png",
            "Test F1 by model and resampling strategy",
        ),
        "ROC curves": (
            "08_roc_curves.png",
            "ROC curves for the best model of each resampling strategy",
        ),
        "Recall vs precision": (
            "09_recall_precision_tradeoff.png",
            "Recall vs precision trade-off by resampling strategy",
        ),
    }
    image_name, caption = diagnostic_charts[chart_name]
    with st.container(border=True):
        st.image(str(FIGURES_DIR / image_name), caption=caption)
else:
    permutation = read_report("permutation_importance.csv").head(10)
    shap_table = read_report("shap_feature_importance.csv").head(10)
    exp_left, exp_right = st.columns(2, gap="large")
    with exp_left:
        with st.container(border=True):
            st.markdown("**Permutation importance**")
            st.caption("Drop in test ROC AUC when the raw feature is shuffled.")
            chart = (
                alt.Chart(permutation)
                .mark_bar(color=BLUE, cornerRadiusEnd=4)
                .encode(
                    x=alt.X("importance_mean:Q", title="Drop in ROC AUC"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("feature:N", title="Feature"),
                        alt.Tooltip("importance_mean:Q", format=".4f"),
                        alt.Tooltip("importance_std:Q", title="Std", format=".4f"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(chart)
    with exp_right:
        with st.container(border=True):
            st.markdown("**SHAP importance**")
            st.caption("Mean |SHAP value| aggregated back to raw features.")
            chart = (
                alt.Chart(shap_table)
                .mark_bar(color=RED, cornerRadiusEnd=4)
                .encode(
                    x=alt.X("mean_abs_shap:Q", title="Mean |SHAP value|"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("feature:N", title="Feature"),
                        alt.Tooltip("mean_abs_shap:Q", format=".4f"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(chart)
    beeswarm = st.expander(
        "SHAP beeswarm (top encoded features)",
        icon=":material/bubble_chart:",
        on_change="rerun",
    )
    if beeswarm.open:
        with beeswarm:
            st.image(
                str(FIGURES_DIR / "11_shap_beeswarm.png"),
                caption="SHAP beeswarm for the top encoded features",
                width=820,
            )
    st.caption(
        "SHAP explains model behaviour, not causality. One-hot columns are summed "
        "back to their original feature for the aggregated chart."
    )
