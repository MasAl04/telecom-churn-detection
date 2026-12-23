import altair as alt
import streamlit as st

from churn_utils import RED, get_metadata, load_dataset, read_report

metadata = get_metadata()
df = load_dataset()
threshold = float(metadata["threshold"]["value"])
test_metrics = metadata["test_metrics_at_threshold"]
model_meta = metadata["model"]

st.caption(
    "Which customers are about to leave, and who should the retention team "
    "call first? Built from the final Gradient Boosting pipeline in `Model/churn.ipynb`."
)

with st.container(horizontal=True, gap="small"):
    st.metric("Customers", f"{len(df):,}", border=True)
    st.metric(
        "Observed churn rate",
        f"{(df['Churn'] == 'Yes').mean():.1%}",
        border=True,
    )
    st.metric(
        "Churners caught",
        f"{test_metrics['recall']:.1%}",
        border=True,
    )
    st.metric("ROC AUC", f"{test_metrics['roc_auc']:.3f}", border=True)
    st.metric("Tuned threshold", f"{threshold:.3f}", border=True)

with st.container(border=True):
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown("**How the pipeline works**")
        st.markdown(
            "1. **Clean** the data: fix `TotalCharges`, check duplicates and missing values.\n"
            "2. **Split** 80/20 before preprocessing so the test set stays honest.\n"
            "3. **Explore** churn patterns on the training data only.\n"
            "4. **Train** 4 models × 4 resampling strategies with 5-fold cross-validation.\n"
            "5. **Select** by CV F1, tune the threshold on out-of-fold predictions, "
            "then evaluate once on the test set."
        )
    with right:
        st.markdown("**Result in one line**")
        st.markdown(
            "The final model catches **8 in 10 customers who churn**, while the "
            "campaign contacts about **41%** of the test base."
        )
        st.markdown(
            f"- Accuracy **{test_metrics['accuracy']:.1%}** · "
            f"Precision **{test_metrics['precision']:.1%}**\n"
            f"- Recall **{test_metrics['recall']:.1%}** · "
            f"F1 **{test_metrics['f1']:.3f}**\n"
            f"- **{model_meta['name']} + {model_meta['resampling']}** · "
            f"CV F1 **{metadata['model_selection']['cv_f1']:.4f}**"
        )

shap_table = read_report("shap_feature_importance.csv").head(8)

with st.container(border=True):
    st.markdown("**What drives churn**")
    chart_col, text_col = st.columns([1.65, 1], gap="large")
    with chart_col:
        chart = (
            alt.Chart(shap_table)
            .mark_bar(color=RED, cornerRadiusEnd=4)
            .encode(
                x=alt.X("mean_abs_shap:Q", title="Mean |SHAP value|"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=[
                    alt.Tooltip("feature:N", title="Feature"),
                    alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP|", format=".3f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(chart)
    with text_col:
        st.caption(
            "SHAP feature importance, aggregated back to raw features. Higher values "
            "mean the feature moves churn predictions more."
        )
        st.markdown(
            "**Contract type** and **tenure** dominate, followed by **online security**, "
            "**internet service**, **payment method**, and **tech support**.\n\n"
            "In plain terms: month-to-month customers with short tenure, fiber-optic "
            "internet, electronic-check billing, and no support add-ons are the "
            "highest-risk group.\n\n"
            "These are patterns learned by the model, not proof of cause and effect."
        )

st.caption(
    "Dataset: IBM Telco Customer Churn (7,043 customers). "
    "Full methodology: `Model/churn.ipynb` and `docs/TECHNICAL.md`."
)
