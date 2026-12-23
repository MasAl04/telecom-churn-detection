import altair as alt
import pandas as pd
import streamlit as st

from churn_utils import (
    BLUE,
    GREY,
    RED,
    confusion_chart,
    get_metadata,
    get_test_probabilities,
    net_benefit_curve,
    simulate_economics,
    threshold_metrics,
)

metadata = get_metadata()
tuned_threshold = float(metadata["threshold"]["value"])
assumptions = metadata["threshold"]["assumptions"]
y_true, probability = get_test_probabilities()

st.caption(
    f"Historical what-if simulation on the {len(y_true):,} test customers. Change the threshold "
    "or business assumptions to see how the economics move."
)

with st.container(border=True):
    st.subheader("Assumptions")
    col1, col2, col3, col4 = st.columns(4, gap="large")
    threshold = col1.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=tuned_threshold,
        step=0.001,
        format="%.3f",
        key="sim_threshold",
    )
    customer_value = col2.number_input(
        "Customer value (USD)",
        min_value=100,
        max_value=5000,
        value=int(assumptions.get("customer_value_usd", 500)),
        step=50,
        key="sim_customer_value",
    )
    contact_cost = col3.number_input(
        "Cost per contact (USD)",
        min_value=1,
        max_value=500,
        value=int(assumptions.get("contact_cost_usd", 20)),
        step=5,
        key="sim_contact_cost",
    )
    success_rate = col4.slider(
        "Retention success rate",
        min_value=0.05,
        max_value=0.80,
        value=float(assumptions.get("retention_success_rate", 0.25)),
        step=0.05,
        format="%.2f",
        key="sim_success_rate",
    )
    st.caption(
        f"Defaults come from the notebook: customer value ${customer_value:,}, "
        f"contact cost ${contact_cost:,}, retention success {success_rate:.0%}, "
        "and a 40% contact-capacity limit used to tune the threshold."
    )

metrics = threshold_metrics(y_true, probability, threshold)
economics = simulate_economics(metrics, customer_value, contact_cost, success_rate)

with st.container(horizontal=True):
    st.metric(
        "Churners caught",
        f"{metrics['tp']} / {metrics['tp'] + metrics['fn']}",
        border=True,
    )
    st.metric("Customers contacted", f"{metrics['contacts']:,}", border=True)
    st.metric("Customers saved (est.)", f"{economics['saved']:,.0f}", border=True)
    st.metric("Value retained (est.)", f"${economics['value_retained']:,.0f}", border=True)
    st.metric("Campaign cost (est.)", f"${economics['campaign_cost']:,.0f}", border=True)
    st.metric("Net benefit (est.)", f"${economics['net_benefit']:,.0f}", border=True)

curve = net_benefit_curve(y_true, probability, customer_value, contact_cost, success_rate)

with st.container(border=True):
    st.markdown("**Net benefit and threshold trade-off**")
    left, right = st.columns([1.8, 1], gap="large")

    with left:
        line = (
            alt.Chart(curve)
            .mark_line(color=BLUE, strokeWidth=2)
            .encode(
                x=alt.X("threshold:Q", title="Decision threshold"),
                y=alt.Y(
                    "net_benefit:Q",
                    title="Estimated net benefit (USD)",
                    axis=alt.Axis(format="$,.0f"),
                ),
                tooltip=[
                    alt.Tooltip("threshold:Q", format=".3f"),
                    alt.Tooltip("net_benefit:Q", format="$,.0f"),
                    alt.Tooltip("recall:Q", format=".1%"),
                    alt.Tooltip("precision:Q", format=".1%"),
                    alt.Tooltip("contacts:Q", format=","),
                ],
            )
        )
        tuned_rule = (
            alt.Chart(pd.DataFrame({"threshold": [tuned_threshold]}))
            .mark_rule(color=GREY, strokeDash=[4, 4])
            .encode(x="threshold:Q")
        )
        current_rule = (
            alt.Chart(pd.DataFrame({"threshold": [threshold]}))
            .mark_rule(color=RED, strokeWidth=2)
            .encode(x="threshold:Q")
        )
        current_point = (
            alt.Chart(
                pd.DataFrame(
                    {"threshold": [threshold], "net_benefit": [economics["net_benefit"]]}
                )
            )
            .mark_circle(size=95, color=RED)
            .encode(x="threshold:Q", y="net_benefit:Q")
        )
        st.altair_chart(
            (line + tuned_rule + current_rule + current_point).properties(height=330)
        )
        st.caption(
            f"Solid red = selected threshold {threshold:.3f}; dashed grey = tuned "
            f"threshold {tuned_threshold:.3f}."
        )

    with right:
        st.markdown("**At this threshold**")
        st.altair_chart(confusion_chart(metrics))
        st.markdown(
            f"- Recall **{metrics['recall']:.1%}** · Precision **{metrics['precision']:.1%}**\n"
            f"- F1 **{metrics['f1']:.3f}** · ROC AUC **{metrics['roc_auc']:.3f}**\n"
            f"- Contact rate **{metrics['contact_rate']:.1%}** of test base"
        )

st.caption(
    "These figures are illustrative what-if estimates, not guarantees. The tuned "
    "threshold was selected on out-of-fold training predictions under a 40% "
    "contact-capacity limit, not on the test set. Probabilities are not calibrated; "
    "use them as relative risk rather than exact odds."
)
