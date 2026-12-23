import pandas as pd
import streamlit as st

from churn_utils import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NO_INTERNET_SERVICE,
    NO_PHONE_SERVICE,
    categorical_options,
    get_metadata,
    get_model,
    load_dataset,
    score,
    service_combination_issues,
)

metadata = get_metadata()
dataset = load_dataset()
tuned_threshold = float(metadata["threshold"]["value"])
bands = metadata.get("risk_bands", {})
low_upper = float(bands.get("low_upper", 0.30))
medium_upper = float(bands.get("medium_upper", 0.60))

with st.container(border=True):
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=tuned_threshold,
        step=0.001,
        format="%.3f",
        key="prediction_threshold",
        help="Default is the tuned threshold from out-of-fold predictions.",
    )
    st.caption(
        f"Default **{tuned_threshold:.3f}** · Risk bands: low < {low_upper:.0%}, "
        f"medium < {medium_upper:.0%}, high ≥ {medium_upper:.0%}. Probabilities are "
        "not calibrated; treat them as relative risk, not exact odds."
    )

single_tab, batch_tab = st.tabs(["Single customer", "Batch CSV"])

with single_tab:
    options = {
        column: categorical_options(dataset, column)
        for column in CATEGORICAL_COLUMNS
    }

    with st.container(border=True):
        st.subheader("Customer details")
        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.markdown("**Account**")
            tenure = st.slider("Tenure (months)", 0, 72, 12, key="f_tenure")
            contract = st.selectbox("Contract", options["Contract"], key="f_contract")
            paperless = st.selectbox(
                "Paperless billing", options["PaperlessBilling"], key="f_paperless"
            )
            payment = st.selectbox(
                "Payment method", options["PaymentMethod"], key="f_payment"
            )
            monthly = st.number_input(
                "Monthly charges (USD)",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0,
                key="f_monthly",
            )
            total = st.number_input(
                "Total charges (USD)",
                min_value=0.0,
                max_value=10000.0,
                value=840.0,
                step=10.0,
                key="f_total",
            )

        with col2:
            st.markdown("**Demographics & connectivity**")
            gender = st.selectbox("Gender", options["gender"], key="f_gender")
            senior = st.selectbox(
                "Senior citizen",
                [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
                key="f_senior",
            )
            partner = st.selectbox("Partner", options["Partner"], key="f_partner")
            dependents = st.selectbox(
                "Dependents", options["Dependents"], key="f_dependents"
            )
            phone_options = options["PhoneService"]
            phone_index = (
                phone_options.index("Yes") if "Yes" in phone_options else 0
            )
            phone = st.selectbox(
                "Phone service",
                phone_options,
                index=phone_index,
                key="f_phone",
            )
            if phone == "No":
                multiple_options = [NO_PHONE_SERVICE]
            else:
                multiple_options = [
                    value
                    for value in options["MultipleLines"]
                    if value != NO_PHONE_SERVICE
                ]
            if st.session_state.get("f_multiple") not in multiple_options:
                st.session_state["f_multiple"] = multiple_options[0]
            multiple = st.selectbox(
                "Multiple lines",
                multiple_options,
                key="f_multiple",
                disabled=phone == "No",
            )
            internet = st.selectbox(
                "Internet service", options["InternetService"], key="f_internet"
            )

        with col3:
            st.markdown("**Add-on services**")
            if internet == "No":
                addon_options = [NO_INTERNET_SERVICE]
                st.caption(
                    "No internet service selected: add-ons are fixed to "
                    "`No internet service`."
                )
            else:
                addon_options = [
                    value
                    for value in options["OnlineSecurity"]
                    if value != NO_INTERNET_SERVICE
                ]

            def addon_selectbox(label: str, key: str) -> str:
                if st.session_state.get(key) not in addon_options:
                    st.session_state[key] = addon_options[0]
                return st.selectbox(
                    label,
                    addon_options,
                    key=key,
                    disabled=internet == "No",
                )

            security = addon_selectbox("Online security", "f_security")
            backup = addon_selectbox("Online backup", "f_backup")
            protection = addon_selectbox("Device protection", "f_protection")
            support = addon_selectbox("Tech support", "f_support")
            tv = addon_selectbox("Streaming TV", "f_tv")
            movies = addon_selectbox("Streaming movies", "f_movies")

        submitted = st.button(
            "Score customer", type="primary", icon=":material/online_prediction:"
        )

    if submitted:
        row = pd.DataFrame(
            [
                {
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
                }
            ]
        )[FEATURE_COLUMNS]

        try:
            result = score(
                get_model(),
                row,
                threshold=threshold,
                low_upper=low_upper,
                medium_upper=medium_upper,
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not score this customer: {exc}")
        else:
            probability = float(result["churn_probability"].iloc[0])
            band = str(result["risk_band"].iloc[0])
            flagged = int(result["churn_prediction"].iloc[0])
            badge_color = {"low": "green", "medium": "orange", "high": "red"}[band]

            with st.container(border=True):
                st.subheader("Prediction")
                with st.container(horizontal=True):
                    st.metric("Churn probability", f"{probability:.1%}", border=True)
                    st.metric("Risk band", band.capitalize(), border=True)
                    st.metric(
                        "Action", "Contact" if flagged else "No action", border=True
                    )
                st.progress(
                    min(max(probability, 0.0), 1.0),
                    text=f"Churn probability {probability:.1%}",
                )
                st.badge(f"{band.capitalize()} risk", color=badge_color)
                st.caption(
                    f"Flagged at threshold {threshold:.3f}. Risk bands use fixed "
                    f"cutoffs ({low_upper:.0%} / {medium_upper:.0%}), independent of "
                    "the decision threshold."
                )

with batch_tab:
    st.write(
        "Upload a CSV with the same feature columns as the training data. "
        "The `Churn` column is ignored if present."
    )
    template = dataset[FEATURE_COLUMNS].head(3).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV template",
        data=template,
        file_name="churn_input_template.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    uploaded = st.file_uploader("Customer CSV", type=["csv"], key="batch_file")

    if uploaded is not None:
        try:
            features = pd.read_csv(uploaded).drop(columns=["Churn"], errors="ignore")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the CSV: {exc}")
        else:
            if features.empty:
                st.error("The uploaded file has no rows.")
            else:
                missing = [c for c in FEATURE_COLUMNS if c not in features.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                else:
                    issues = service_combination_issues(features)
                    if issues:
                        preview = "\n".join(f"- {issue}" for issue in issues[:5])
                        remaining = len(issues) - 5
                        more = f"\n- ... and {remaining} more" if remaining > 0 else ""
                        st.error(
                            "Inconsistent service combinations found. Fix these rows "
                            f"before scoring:\n{preview}{more}"
                        )
                    else:
                        try:
                            result = score(
                                get_model(),
                                features,
                                threshold=threshold,
                                low_upper=low_upper,
                                medium_upper=medium_upper,
                            )
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Could not score the uploaded customers: {exc}")
                        else:
                            combined = pd.concat(
                                [
                                    features.reset_index(drop=True),
                                    result.reset_index(drop=True),
                                ],
                                axis=1,
                            ).sort_values("churn_probability", ascending=False)
                            flagged = int(result["churn_prediction"].sum())
                            high_risk = int((result["risk_band"] == "high").sum())

                            with st.container(horizontal=True):
                                st.metric(
                                    "Customers scored", f"{len(result):,}", border=True
                                )
                                st.metric(
                                    "Flagged for contact", f"{flagged:,}", border=True
                                )
                                st.metric("High risk", f"{high_risk:,}", border=True)

                            st.dataframe(
                                combined,
                                hide_index=True,
                                column_config={
                                    "churn_probability": st.column_config.ProgressColumn(
                                        "Churn probability",
                                        min_value=0,
                                        max_value=1,
                                        format="percent",
                                    ),
                                    "churn_prediction": st.column_config.NumberColumn(
                                        "Flagged", format="%d"
                                    ),
                                },
                            )
                            st.download_button(
                                "Download scores",
                                data=combined.to_csv(index=False).encode("utf-8"),
                                file_name="churn_scores.csv",
                                mime="text/csv",
                                icon=":material/download:",
                            )
