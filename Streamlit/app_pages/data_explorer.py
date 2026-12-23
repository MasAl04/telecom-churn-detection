import altair as alt
import pandas as pd
import streamlit as st

from churn_utils import BLUE, RED, get_train_frame, load_dataset

raw = load_dataset()
train = get_train_frame().copy()

with st.container(horizontal=True, gap="small"):
    st.metric("Rows", f"{len(raw):,}", border=True)
    st.metric("Columns", f"{raw.shape[1]}", border=True)
    st.metric("Duplicate rows", f"{int(raw.duplicated().sum()):,}", border=True)
    st.metric("Missing TotalCharges", f"{int(raw['TotalCharges'].isna().sum())}", border=True)
    st.metric("Churn rate", f"{(raw['Churn'] == 'Yes').mean():.1%}", border=True)

st.caption(
    f"Charts use the {len(train):,}-row training split, matching the notebook's "
    "EDA-on-train rule. The 20% test split stays untouched until final evaluation."
)

train["tenure_group"] = pd.cut(
    train["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"],
)
train["charge_band"] = pd.cut(
    train["MonthlyCharges"],
    bins=[0, 35, 70, 100, 200],
    labels=["< $35", "$35–70", "$70–100", "> $100"],
)

with st.container(border=True):
    st.markdown("**Class balance and churn by segment**")
    left, right = st.columns([1, 1.8], gap="large")

    with left:
        counts = (
            train["Churn"]
            .value_counts()
            .reindex(["No", "Yes"])
            .rename_axis("Churn")
            .reset_index(name="customers")
        )
        counts["share"] = counts["customers"] / counts["customers"].sum()
        class_chart = (
            alt.Chart(counts)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Churn:N", title=None, sort=["No", "Yes"]),
                y=alt.Y("customers:Q", title="Customers"),
                color=alt.Color(
                    "Churn:N",
                    scale=alt.Scale(domain=["No", "Yes"], range=[BLUE, RED]),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("Churn:N", title="Churn"),
                    alt.Tooltip("customers:Q", format=","),
                    alt.Tooltip("share:Q", format=".1%"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(class_chart)
        non_churn = int((train["Churn"] == "No").sum())
        churn = int((train["Churn"] == "Yes").sum())
        st.caption(f"Class imbalance ratio: {non_churn / churn:.2f}:1 (No : Yes).")

    with right:
        segment = st.selectbox(
            "Segment by",
            [
                "Contract",
                "InternetService",
                "PaymentMethod",
                "TechSupport",
                "OnlineSecurity",
                "PaperlessBilling",
                "tenure_group",
                "charge_band",
            ],
            key="eda_segment",
        )
        grouped = (
            train.groupby(segment, observed=True)["ChurnFlag"]
            .agg(customers="size", churn_rate="mean")
            .reset_index()
        )
        grouped["churn_rate"] = grouped["churn_rate"].round(4)

        segment_chart = (
            alt.Chart(grouped)
            .mark_bar(color=RED, cornerRadiusEnd=4)
            .encode(
                x=alt.X(f"{segment}:N", title=None, sort="-y", axis=alt.Axis(labelAngle=-25)),
                y=alt.Y(
                    "churn_rate:Q",
                    title="Churn rate",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                tooltip=[
                    alt.Tooltip(f"{segment}:N", title=segment),
                    alt.Tooltip("customers:Q", format=","),
                    alt.Tooltip("churn_rate:Q", format=".1%"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(segment_chart)

    st.dataframe(
        grouped,
        hide_index=True,
        column_config={
            "churn_rate": st.column_config.ProgressColumn(
                "Churn rate", min_value=0, max_value=1, format="percent"
            ),
            "customers": st.column_config.NumberColumn("Customers", format="%,d"),
        },
    )

outliers = st.expander("Outlier check", icon=":material/query_stats:", on_change="rerun")
if outliers.open:
    with outliers:
        st.caption(
            "Boxplots for the numeric features on the training split. "
            "SeniorCitizen is binary and omitted."
        )
        columns = st.columns(3)
        for column, feature in zip(columns, ["tenure", "MonthlyCharges", "TotalCharges"]):
            with column:
                box = (
                    alt.Chart(train[[feature]].dropna())
                    .mark_boxplot(extent="min-max", color=BLUE)
                    .encode(y=alt.Y(f"{feature}:Q", title=feature))
                    .properties(height=240)
                )
                st.altair_chart(box)

quality = st.expander("Data quality & raw preview", icon=":material/table_chart:", on_change="rerun")
if quality.open:
    with quality:
        missing = (
            raw.isna()
            .sum()
            .loc[lambda s: s > 0]
            .rename_axis("column")
            .reset_index(name="missing")
        )
        if missing.empty:
            st.write("No missing values in the raw dataset.")
        else:
            st.write("Columns with missing values in the raw dataset:")
            st.dataframe(missing, hide_index=True)
        st.write("First 100 rows of the training split:")
        st.dataframe(train.drop(columns=["ChurnFlag"]).head(100), hide_index=True)
