# Telecom Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.14-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A practical early-warning system for customer churn: it learns from past customer
behaviour and flags the people most likely to leave, so a retention team can act
before they cancel.

**Result in one line:** the final model catches **80% of customers who actually
churn**, with a **ROC AUC of 0.84** — and a decision threshold tuned to fit the
retention team's contact capacity.

---

## The Problem

About **1 in 4 customers** in this dataset leave the company. Losing a customer
costs far more than a retention offer, but contacting everyone is wasteful. The
question is simple: *who should we call first?*

## What This Project Does

I took a public dataset of 7,043 telecom customers, cleaned it, trained and compared
several models, and picked the one that finds the most real churners. The output is
a churn probability per customer, a simple risk band, and a batch scoring script.

## How I Did It

1. **Understand the data.** 7,043 customers, 20 columns: demographics, services,
   account details, and whether the customer left (`Churn`).
2. **Split honestly.** 80% for training, 20% held out for a final test.
3. **Look for patterns.** Checked class balance, missing values, outliers, and how
   churn relates to the available features.
4. **Train and compare.** 4 models (Logistic Regression, Random Forest, Gradient
   Boosting, KNN) × 4 ways to handle the class imbalance (none, SMOTE,
   RandomUnderSampler, SMOTEENN) = 16 combinations, tuned with 5-fold
   cross-validation.
5. **Choose, test once, explain.** The model was selected using cross-validation
   scores, the decision threshold was tuned on out-of-fold predictions under a
   contact-capacity limit, and the result was measured once on the test set.

All preprocessing and resampling happen *inside* the cross-validation pipeline, so
no information from the test set leaks into training.

## What I Found

| What | Number | What it means |
|---|---:|---|
| Churners caught (recall) | **80%** | 8 out of 10 customers who really leave get flagged |
| Flagged correctly (precision) | **51%** | about half of the people we contact are truly at risk |
| Customers contacted | **41%** | the campaign stays within the team's capacity |
| Overall accuracy | **74%** | only slightly above the "nobody churns" baseline (73%), but far better at finding churners |

The best setup was **Gradient Boosting + SMOTE**, with the decision threshold set
at **0.405** on out-of-fold predictions — never on the test set.

![Test F1 heatmap](reports/figures/06_test_f1_heatmap.png)

## What Drives Churn

The model relies most on **contract type** and **tenure**, followed by internet
service, online security, payment method, and tech support. In plain terms:
month-to-month customers with short tenure, fiber-optic internet, electronic-check
billing, and no support add-ons are the highest-risk group.

![SHAP feature importance](reports/figures/12_shap_feature_importance.png)

These are patterns learned by the model, not proof of cause and effect.

## Why Accuracy Isn't Everything

A model that simply says "nobody will churn" is already **73% accurate** — and
completely useless. It misses every single customer who leaves. For retention,
**recall matters more than accuracy**: a missed churner is expensive, while an
extra friendly call is cheap.

## Business Impact

Illustrative scenario on the 1,409 test customers (374 of them actually churned).
Assumptions: customer value **$500**, campaign cost **$20 per contact**, retention
success rate **25%**, and a contact budget of **40% of customers**.

| | Final model | Simple baseline |
|---|---:|---:|
| Churners caught | 299 / 374 | 209 / 374 |
| Customers contacted | ~584 | ~318 |
| Customers saved (est.) | ~75 | ~52 |
| Value retained (est.) | ~$37,375 | ~$26,125 |
| Campaign cost (est.) | ~$11,680 | ~$6,360 |
| **Net benefit (est.)** | **~$25,695** | **~$19,765** |

These numbers are a **what-if illustration**, not a guarantee. Replace the
assumptions with real customer lifetime value, retention cost, and success rate
before using them for decisions.

## Try It Yourself

Score a CSV of customers (the `Churn` column is ignored if present):

```bash
python src/predict.py --input Dataset/IT_customer_churn.csv --output churn_scores.csv
```

Scoring uses the tuned threshold stored in `Model/model_metadata.json`
(**0.405**). Override it if your contact capacity or cost assumptions differ:

```bash
python src/predict.py --input new_customers.csv --output scores.csv --threshold 0.55
```

Output columns: `churn_probability`, `churn_prediction`, `risk_band`
(`low` < 0.30 · `medium` < 0.60 · `high`).

Or load the trained model directly:

```python
import joblib

model = joblib.load("Model/best_model.joblib")
proba = model.predict_proba(customer_df)[:, 1]
```

<details>
<summary><strong>Run the full notebook</strong></summary>

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
jupyter lab Model/churn.ipynb
```

Run **Restart & Run All** from the project root so the relative dataset path
resolves.

</details>

## Run the Dashboard

```bash
streamlit run Streamlit/app.py
```
or run at :
```bash
https://telecom-churn-detection.streamlit.app/
```

Five pages: **Overview** (key metrics + SHAP drivers), **Data explorer** (class
balance, churn rate by segment, outliers, data quality), **Model performance**
(interactive test-set threshold, confusion matrix, ROC, experiment tables,
diagnostics, SHAP), **Retention simulator** (threshold and business assumptions),
and **Churn prediction** (single customer or batch CSV, with downloadable scores).

The original single-file dashboard is still available:

```bash
streamlit run app.py
```

## Limitations

- The decision threshold is tuned on out-of-fold predictions for a **40% contact
  budget**; a different capacity or cost assumption would move it.
- Probabilities are **not calibrated** yet, so use the ranking and risk bands more
  than the raw probability value.
- No feature engineering (e.g. tenure buckets, charge ratios) has been tried.
- The dataset is a **public snapshot** (IBM Telco, 7,043 rows), not live company data.
- The test set was already used to compare models in earlier versions of this
  project, so the final scores should be treated as slightly optimistic. A fresh
  holdout would be the cleanest check.
- The best model wins by a **very small margin** over Logistic Regression + SMOTE
  (CV F1 0.6335 vs 0.6334), so "best" here means "best in this comparison", not
  "clearly superior".

## Conclussion

**In plain English:** This project predicts which telecom customers are about to leave, so the retention team can call them first.

**The bottom line:** Our best model catches about 8 out of 10 customers who will actually leave. That's far better than guessing — a "nobody leaves" model would only be right 73% of the time but miss everyone.

**What this means for business:** By calling the 40% of customers flagged as highest risk, the team can potentially save about 75 customers. At $500 average customer value and $20 per contact cost, this approach could retain roughly $37K worth of business for about $11.7K in calling costs — a net benefit of about $25.7K.

**Key takeaway:** Don't rely on overall accuracy (74%) — focus on recall. Missing a churner is expensive; calling an extra customer is cheap. The model helps prioritize who to call first.

**Next steps:** Try the prediction tool yourself, or adjust the threshold if your team can contact more or fewer customers.

## Technical Details

Full methodology, cross-validation tables, all experiment results, and the
changelog live in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

Supporting files:

- `reports/cv_results_top10.csv` — cross-validation results
- `reports/test_results_top10.csv` — test-set results
- `reports/resampling_summary.csv` — effect of each resampling strategy
- `reports/figures/` — all exported charts
- `Model/churn.ipynb` — end-to-end notebook
- `Model/model_metadata.json` — tuned threshold, assumptions, and version info
- `src/explain.py` — permutation importance + SHAP report
- `Streamlit/` — multi-page Streamlit dashboard (`streamlit run Streamlit/app.py`)
- `app.py` — original single-file Streamlit dashboard
- `tests/` — scoring, CLI, and dashboard tests

```bash
pytest -q                 # run tests
python src/explain.py     # regenerate SHAP / permutation outputs
```

## Dataset & License

Data: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
on Kaggle (7,043 customers, 20 columns). Dataset terms follow the source page.

Code: [MIT](LICENSE).

**Tech stack:** pandas · numpy · scikit-learn · imbalanced-learn · matplotlib ·
seaborn · shap · streamlit · pytest · joblib · Jupyter
