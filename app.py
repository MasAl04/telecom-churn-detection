"""Interactive Streamlit dashboard for the telecom churn project.

Run from the project root:

    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_metadata, load_model, score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Dataset" / "IT_customer_churn.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RANDOM_STATE = 42

st.set_page_config(
    page_title="Telecom Churn",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_metadata() -> dict:
    return load_metadata()


@st.cache_data
def get_test_scored():
    from sklearn.model_selection import train_test_split
    df = load_dataset()
    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    threshold = get_metadata()["threshold"]["value"]
    scores = score(get_model(), X_test, threshold=threshold)
    return X_test, y_test, scores


@st.cache_data
def read_report(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def confusion_counts(y_true: pd.Series, y_pred: pd.Series) -> tuple[int, int, int, int]:
    y_true = y_true.reset_index(drop=True)
    y_pred = y_pred.reset_index(drop=True)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tn, fp, fn, tp


def page_overview() -> None:
    metadata = get_metadata()
    threshold = metadata["threshold"]["value"]
    df = load_dataset()
    _, y_test, scores = get_test_scored()
    tn, fp, fn, tp = confusion_counts(y_test, scores["churn_prediction"])
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)

    st.title("Telecom Customer Churn")
    st.write(
        "Which customers are about to leave — and who should the retention team "
        "call first? This dashboard uses the final Gradient Boosting pipeline."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers in dataset", f"{len(df):,}")
    col2.metric("Churn rate", f"{y_test.mean():.1%}", help="Test split")
    col3.metric("Churners caught", f"{recall:.1%}")
    col4.metric("Decision threshold", f"{threshold:.3f}")

    st.caption(
        "Precision "
        f"{precision:.1%} · Test customers contacted {(tp + fp):,} "
        f"({(tp + fp) / len(scores):.1%}) · ROC AUC "
        f"{metadata['test_metrics_at_threshold']['roc_auc']:.3f}"
    )

    st.subheader("How the pipeline works")
    st.markdown(
        "1. **Clean** the data (fix `TotalCharges`, impute missing values).\n"
        "2. **Split** 80/20 before any preprocessing to keep the test set honest.\n"
        "3. **Explore** churn patterns on the training data only.\n"
        "4. **Train** 4 models × 4 resampling strategies with 5-fold cross-validation.\n"
        "5. **Select** by CV F1, tune the threshold on out-of-fold predictions, "
        "then evaluate once on the test set."
    )

    st.subheader("Retention simulator")
    st.write(
        "Historical simulation on the 1,409 test customers using the tuned "
        "threshold. Change the assumptions to see how the economics move."
    )
    sim1, sim2, sim3 = st.columns(3)
    customer_value = sim1.slider("Customer value (USD)", 100, 2000, 500, 50)
    contact_cost = sim2.slider("Cost per contact (USD)", 5, 100, 20, 5)
    success_rate = sim3.slider("Retention success rate", 0.05, 0.80, 0.25, 0.05)

    saved = tp * success_rate
    retained_value = saved * customer_value
    campaign_cost = (tp + fp) * contact_cost
    net = retained_value - campaign_cost

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Churners caught", f"{tp} / {tp + fn}")
    k2.metric("Customers saved (est.)", f"{saved:,.0f}")
    k3.metric("Value retained (est.)", f"${retained_value:,.0f}")
    k4.metric("Net benefit (est.)", f"${net:,.0f}")

    st.caption(
        f"Campaign cost (est.) ${campaign_cost:,.0f}. These figures are illustrative, "
        "not a guarantee. Replace the assumptions with real CLV and measured lift."
    )


def page_customer_analysis() -> None:
    df = load_dataset()
    st.title("Customer Analysis")
    st.write("Churn rate by customer segment, computed on the full dataset.")

    df = df.copy()
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"],
    )
    df["charge_band"] = pd.cut(
        df["MonthlyCharges"], bins=[0, 35, 70, 100, 200],
        labels=["< $35", "$35–70", "$70–100", "> $100"],
    )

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
    )

    grouped = (
        df.groupby(segment, observed=True)["Churn"]
        .agg(customers="size", churn_rate=lambda s: (s == "Yes").mean())
        .reset_index()
    )
    grouped["churn_rate"] = grouped["churn_rate"].round(3)

    left, right = st.columns([3, 2])
    with left:
        st.bar_chart(
            grouped.set_index(segment)["churn_rate"],
            height=340,
            color="#C44E52",
        )
        st.caption("Churn rate (0–1) per group.")
    with right:
        st.dataframe(grouped, hide_index=True)
        st.caption("Sample size per group is shown in `customers`.")

    st.subheader("What the model relies on")
    st.write(
        "Permutation importance and SHAP agree: **contract type** and **tenure** "
        "dominate, followed by internet service, online security, payment method, "
        "and tech support."
    )
    st.image(str(FIGURES / "12_shap_feature_importance.png"))


def page_model_performance() -> None:
    st.title("Model Performance")
    metadata = get_metadata()
    tabs = st.tabs(["Metrics", "Diagnostics", "Explainability"])

    with tabs[0]:
        st.subheader("Final model at the tuned threshold")
        metrics = metadata["test_metrics_at_threshold"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        c2.metric("Precision", f"{metrics['precision']:.3f}")
        c3.metric("Recall", f"{metrics['recall']:.3f}")
        c4.metric("F1", f"{metrics['f1']:.3f}")
        c5.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

        st.subheader("All experiments (default 0.5 threshold)")
        st.write("Cross-validation, top 10 by F1:")
        st.dataframe(read_report("cv_results_top10.csv"), hide_index=True)
        st.write("Test set, top 10 by F1:")
        st.dataframe(read_report("test_results_top10.csv"), hide_index=True)
        st.write("Effect of each resampling strategy:")
        st.dataframe(read_report("resampling_summary.csv"), hide_index=True)

    with tabs[1]:
        st.image(str(FIGURES / "06_test_f1_heatmap.png"),
                 caption="Test F1 by model and resampling")
        st.image(str(FIGURES / "07_confusion_matrix.png"),
                 caption=f"Confusion matrix at threshold {metadata['threshold']['value']:.3f}")
        st.image(str(FIGURES / "08_roc_curves.png"), caption="ROC curves")
        st.image(str(FIGURES / "09_recall_precision_tradeoff.png"),
                 caption="Recall vs precision trade-off")

    with tabs[2]:
        st.image(str(FIGURES / "10_permutation_importance.png"),
                 caption="Permutation importance (drop in ROC AUC)")
        st.image(str(FIGURES / "11_shap_beeswarm.png"),
                 caption="SHAP beeswarm, top encoded features")
        st.image(str(FIGURES / "12_shap_feature_importance.png"),
                 caption="SHAP importance aggregated to raw features")
        st.caption(
            "SHAP explains model behaviour, not causality. One-hot columns are "
            "summed back to their original feature for the aggregated chart."
        )


def categorical_options(df: pd.DataFrame, column: str) -> list:
    return sorted(df[column].dropna().astype(str).unique().tolist())


def page_prediction() -> None:
    metadata = get_metadata()
    threshold = metadata["threshold"]["value"]
    df = load_dataset()
    feature_columns = [c for c in df.columns if c != "Churn"]

    st.title("Churn Prediction")
    st.caption(
        f"Decision threshold: {threshold:.3f}. Probabilities are not calibrated; "
        "treat them as relative risk, not exact odds."
    )

    single_tab, batch_tab = st.tabs(["Single customer", "Batch CSV"])

    with single_tab:
        options = {c: categorical_options(df, c) for c in df.columns if c != "Churn"}

        with st.form("single_customer"):
            st.subheader("Customer details")
            c1, c2, c3 = st.columns(3)

            gender = c1.selectbox("Gender", options["gender"])
            senior = c1.selectbox("Senior citizen", [0, 1])
            partner = c1.selectbox("Partner", options["Partner"])
            dependents = c1.selectbox("Dependents", options["Dependents"])

            tenure = c2.slider("Tenure (months)", 0, 72, 12)
            contract = c2.selectbox("Contract", options["Contract"])
            paperless = c2.selectbox("Paperless billing", options["PaperlessBilling"])
            payment = c2.selectbox("Payment method", options["PaymentMethod"])
            monthly = c2.number_input("Monthly charges (USD)", 0.0, 200.0, 70.0, 1.0)

            phone = c3.selectbox("Phone service", options["PhoneService"])
            multiple = c3.selectbox("Multiple lines", options["MultipleLines"])
            internet = c3.selectbox("Internet service", options["InternetService"])
            security = c3.selectbox("Online security", options["OnlineSecurity"])
            backup = c3.selectbox("Online backup", options["OnlineBackup"])
            protection = c3.selectbox("Device protection", options["DeviceProtection"])
            support = c3.selectbox("Tech support", options["TechSupport"])
            tv = c3.selectbox("Streaming TV", options["StreamingTV"])
            movies = c3.selectbox("Streaming movies", options["StreamingMovies"])
            total = c3.number_input("Total charges (USD)", 0.0, 10000.0, 800.0, 10.0)

            submitted = st.form_submit_button("Score customer")

        if submitted:
            row = pd.DataFrame(
                [{
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone,
                    "MultipleLines": multiple,
                    "InternetService": internet,
                    "OnlineSecurity": security,
                    "OnlineBackup": backup,
                    "DeviceProtection": protection,
                    "TechSupport": support,
                    "StreamingTV": tv,
                    "StreamingMovies": movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                }]
            )[feature_columns]

            result = score(get_model(), row, threshold=threshold)
            probability = float(result["churn_probability"].iloc[0])
            band = result["risk_band"].iloc[0]
            flagged = int(result["churn_prediction"].iloc[0])

            m1, m2, m3 = st.columns(3)
            m1.metric("Churn probability", f"{probability:.1%}")
            m2.metric("Risk band", band.upper())
            m3.metric("Action", "Contact" if flagged else "No action")
            st.progress(min(max(probability, 0.0), 1.0))

    with batch_tab:
        st.write(
            "Upload a CSV with the same columns as the training data. "
            "The `Churn` column is ignored if present."
        )
        uploaded = st.file_uploader("Customer CSV", type=["csv"])

        if uploaded is not None:
            try:
                features = pd.read_csv(uploaded).drop(columns=["Churn"], errors="ignore")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the CSV: {exc}")
                return

            if features.empty:
                st.error("The uploaded file has no rows.")
                return

            missing = [c for c in feature_columns if c not in features.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
                return

            result = score(get_model(), features, threshold=threshold)
            combined = pd.concat([features, result], axis=1)
            flagged = int(result["churn_prediction"].sum())

            s1, s2, s3 = st.columns(3)
            s1.metric("Customers scored", f"{len(result):,}")
            s2.metric("Flagged for contact", f"{flagged:,}")
            s3.metric("High risk", f"{int((result['risk_band'] == 'high').sum()):,}")

            st.dataframe(combined, hide_index=True)
            st.download_button(
                "Download scores",
                data=combined.to_csv(index=False).encode("utf-8"),
                file_name="churn_scores.csv",
                mime="text/csv",
            )


st.sidebar.title("Telecom Churn")
page = st.sidebar.radio(
    "Page",
    ["Overview", "Customer Analysis", "Model Performance", "Churn Prediction"],
)
st.sidebar.caption(
    "Dataset: IBM Telco Customer Churn (7,043 customers).\n\n"
    "Model: Gradient Boosting + SMOTE."
)

if page == "Overview":
    page_overview()
elif page == "Customer Analysis":
    page_customer_analysis()
elif page == "Model Performance":
    page_model_performance()
else:
    page_prediction()
