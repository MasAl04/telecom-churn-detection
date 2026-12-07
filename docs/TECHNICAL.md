# Technical Documentation — Telecom Churn Prediction

Deep dive for readers who want the methodology, full result tables, and caveats.
For the plain-language overview, see the [main README](../README.md).

---

## 1. Objective

Predict whether a telecom customer will churn, using only information available
before they leave, and turn the prediction into a usable retention score.

**Primary metric:** F1 and recall on the positive (churn) class. Accuracy is
reported but is not the selection criterion, because the target is imbalanced and
missing a churner is more expensive than an extra retention contact.

---

## 2. Dataset

**Source:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(public, 7,043 customers).

| Item | Value |
|---|---|
| Rows | 7,043 |
| Columns | 20 (19 features + `Churn`) |
| Class balance | No = 5,174 (73.46%) · Yes = 1,869 (26.54%) |
| Imbalance ratio | 2.77 : 1 |
| Missing values | `TotalCharges` has 11 blanks |

`TotalCharges` is stored as text because of the blanks. It is converted with
`pd.to_numeric(..., errors='coerce')` before splitting, then imputed with the
median **inside** the pipeline.

| Category | Columns |
|---|---|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod` |
| Billing | `MonthlyCharges`, `TotalCharges` |
| Target | `Churn` (`Yes`/`No`) |

After cleaning: 4 numeric features (`SeniorCitizen`, `tenure`, `MonthlyCharges`,
`TotalCharges`) and 15 categorical features.

![Class distribution](../reports/figures/01_class_distribution.png)

---

## 3. Methodology

### 3.1 Split first, preprocess later

`train_test_split(test_size=0.2, stratify=y, random_state=42)`
→ train 5,634 · test 1,409 · churn rate 26.54% in both.

### 3.2 EDA on training data only

Class distribution and outlier boxplots were produced from the training split.
The test set was not inspected before final evaluation.

### 3.3 Preprocessing inside the pipeline

| Type | Transformation |
|---|---|
| Numeric (4) | `SimpleImputer(median)` → `StandardScaler` |
| Categorical (15) | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown='ignore')` |

### 3.4 Resampling inside cross-validation

The resampler (`SMOTE`, `RandomUnderSampler`, `SMOTEENN`) sits **inside** the
`ImbPipeline`, so it is fit only on the training fold during cross-validation —
never on the full dataset before splitting.

- Models: `LogisticRegression`, `RandomForest`, `GradientBoosting`, `KNN`
- `GridSearchCV`: 5-fold, multi-metric (`accuracy`, `precision`, `recall`, `f1`,
  `roc_auc`), `refit='f1'`
- Total combinations: 4 models × 4 resampling strategies = **16**

| Model | Grid |
|---|---|
| LogisticRegression | `C ∈ {0.1, 1}` |
| RandomForest | `n_estimators ∈ {50, 100}`, `max_depth ∈ {5, 10}` |
| GradientBoosting | `n_estimators ∈ {50, 100}` |
| KNN | `n_neighbors ∈ {3, 5, 7}` |

### 3.5 Model selection

The best configuration is chosen by **cross-validation F1**, not by test F1. The
test set is used once, for the final evaluation of the selected model.

> **Caveat:** earlier versions of this project compared models on the test set, so
> the reported test numbers are mildly optimistic. A fresh holdout would be needed
> for a fully clean estimate. See Limitations.

### 3.6 Threshold optimization

The default 0.5 cutoff is not assumed to be optimal. For the selected pipeline:

1. Generate **out-of-fold (OOF) probabilities** on the training split with 5-fold
   cross-validation (`cross_val_predict`), so no test data is involved.
2. Rank thresholds by expected net benefit
   (`TP × success_rate × CLV − contacts × cost`) under a **40% contact-capacity**
   constraint.
3. Pick the highest-risk 40% of the training base; this maps to
   **threshold = 0.405**.
4. Evaluate the selected threshold once on the test set.

Assumptions used for ranking (illustrative): CLV $500, contact cost $20, retention
success rate 25%. Changing them moves the threshold. The choice and assumptions are
stored in `Model/model_metadata.json`.

### 3.7 Final evaluation

All 16 configurations are refit with their best parameters and scored on the test
set at 0.5 for reporting. Only the CV-selected model is treated as the final model,
and its headline metrics use the tuned threshold.

---

## 4. Results

### 4.1 Cross-validation (top 5 by F1)

| Model | Resampling | CV F1 | CV Recall | CV Precision | CV ROC AUC |
|---|---|---:|---:|---:|---:|
| GradientBoosting | SMOTE | 0.6335 | 0.7231 | 0.5639 | 0.8456 |
| LogisticRegression | SMOTE | 0.6334 | 0.7987 | 0.5249 | 0.8451 |
| GradientBoosting | RandomUnderSampler | 0.6282 | 0.7906 | 0.5212 | 0.8439 |
| RandomForest | SMOTE | 0.6278 | 0.7619 | 0.5344 | 0.8409 |
| LogisticRegression | RandomUnderSampler | 0.6273 | 0.7933 | 0.5188 | 0.8439 |

Full table: [`reports/cv_results_top10.csv`](../reports/cv_results_top10.csv)

Note the gap between the top two: **0.00013**. This is not a meaningful difference;
Logistic Regression + SMOTE is a perfectly defensible alternative, and simpler.

![CV F1 heatmap](../reports/figures/04_cv_f1_heatmap.png)

![CV metrics by model](../reports/figures/03_cv_metrics_by_model.png)

### 4.2 Test set (top 5 by F1)

| Model | Resampling | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---:|---:|---:|---:|---:|
| **GradientBoosting** | **SMOTE** | 0.7722 | 0.5549 | 0.7166 | **0.6254** | 0.8413 |
| RandomForest | SMOTE | 0.7516 | 0.5218 | 0.7674 | 0.6212 | 0.8331 |
| RandomForest | RandomUnderSampler | 0.7459 | 0.5141 | 0.7807 | 0.6200 | 0.8400 |
| LogisticRegression | RandomUnderSampler | 0.7424 | 0.5095 | 0.7861 | 0.6183 | 0.8427 |
| GradientBoosting | RandomUnderSampler | 0.7410 | 0.5078 | 0.7834 | 0.6162 | 0.8390 |

Full table: [`reports/test_results_top10.csv`](../reports/test_results_top10.csv)

![Test metrics by model](../reports/figures/05_test_metrics_by_model.png)

### 4.3 Confusion matrix — final model (threshold 0.405)

![Confusion matrix](../reports/figures/07_confusion_matrix.png)

### 4.4 ROC curves

![ROC curves](../reports/figures/08_roc_curves.png)

### 4.5 Recall vs precision trade-off

![Trade-off](../reports/figures/09_recall_precision_tradeoff.png)

### 4.6 Final model at the tuned threshold (0.405)

| Metric | Value |
|---|---:|
| Accuracy | 0.7445 |
| Precision | 0.5120 |
| Recall | 0.7995 |
| F1 | 0.6242 |
| ROC AUC | 0.8413 |
| True negatives / false positives | 750 / 285 |
| False negatives / true positives | 75 / 299 |
| Customers contacted | 584 (41.5% of the test set) |

The tables in 4.1–4.2 use the default 0.5 threshold so all 16 configurations stay
comparable; the tuned final model is reported separately here.

### 4.7 Interpretability

Permutation importance (drop in test ROC AUC when a raw feature is shuffled):

| Feature | Mean drop | Std |
|---|---:|---:|
| Contract | 0.0757 | 0.0060 |
| tenure | 0.0403 | 0.0032 |
| InternetService | 0.0102 | 0.0039 |
| OnlineSecurity | 0.0067 | 0.0022 |
| TechSupport | 0.0062 | 0.0022 |
| PaperlessBilling | 0.0045 | 0.0024 |
| PaymentMethod | 0.0043 | 0.0020 |

SHAP agrees: `Contract` and `tenure` dominate, followed by `OnlineSecurity`,
`InternetService`, `PaymentMethod`, and `TechSupport`. One-hot columns are summed
back to their original feature for the aggregated chart.

![Permutation importance](../reports/figures/10_permutation_importance.png)

![SHAP beeswarm](../reports/figures/11_shap_beeswarm.png)

![SHAP aggregated importance](../reports/figures/12_shap_feature_importance.png)

Full tables: [`reports/permutation_importance.csv`](../reports/permutation_importance.csv)
and [`reports/shap_feature_importance.csv`](../reports/shap_feature_importance.csv).
Reproduce with `python src/explain.py`.

SHAP explains model behaviour, not causality.

---

## 5. Effect of Resampling

Best value per technique on the test set:

| Resampling | F1 | Recall | Precision | ROC AUC |
|---|---:|---:|---:|---:|
| No Resampling | 0.6040 | 0.5749 | **0.6763** | 0.8466 |
| SMOTE | **0.6254** | 0.7941 | 0.5549 | 0.8413 |
| RandomUnderSampler | 0.6200 | 0.8182 | 0.5141 | 0.8427 |
| SMOTEENN | 0.6129 | **0.8797** | 0.4919 | 0.8367 |

Source: [`reports/resampling_summary.csv`](../reports/resampling_summary.csv)
(maximum per metric within each group — not always the same model).

**Interpretation**

- Without resampling: highest precision, lowest recall → many churners are missed.
- All resampling methods raise recall to **0.79–0.88**, while precision falls to
  **0.49–0.55**.
- SMOTE gives the best F1 balance.
- SMOTEENN catches 88% of churners but produces 51% false alarms.
- ROC AUC stays in a narrow **0.837–0.847** band across techniques. The model's
  ability to separate classes is similar; resampling mainly shifts the effective
  decision threshold.

This is why the choice of resampling is a **business trade-off**, not a purely
technical one.

---

## 6. Business Impact (Illustrative)

Test set: 1,409 customers, 374 actual churners. Final model (Gradient Boosting +
SMOTE) at the tuned threshold **0.405**, compared with a Logistic Regression
baseline at 0.5.

| Metric | Final model | Baseline (LR, no resampling) |
|---|---:|---:|
| Actual churners | 374 | 374 |
| True positives | 299 | 209 |
| Customers contacted | ~584 | ~318 |
| False positives | 285 | ~109 |
| False negatives | 75 | 165 |
| Retention success rate (assumed) | 25% | 25% |
| Expected customers saved | ~75 | ~52 |
| Customer value (assumed) | $500 | $500 |
| Value retained (est.) | ~$37,375 | ~$26,125 |
| Campaign cost (assumed) | $20 / contact | $20 / contact |
| Campaign cost (est.) | ~$11,680 | ~$6,360 |
| **Net benefit (est.)** | **~$25,695** | **~$19,765** |

The final model contacts more people but catches 90 more churners, so the expected
net benefit is higher under these assumptions. All values are **illustrative**.
Replace them with real CLV, margin contribution, retention cost, and measured
intervention lift before using this for decisions.

---

## 7. Reproducibility

### Environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Pinned versions: see [`requirements.txt`](../requirements.txt).

### Run

```bash
cd Project1_ChurnDetection
jupyter lab Model/churn.ipynb
```

Run **Restart & Run All** from the project root; the notebook reads
`Dataset/IT_customer_churn.csv` with a relative path.

### Output

- `Model/best_model.joblib` — GradientBoosting (`n_estimators=50`,
  `learning_rate=0.1`, `max_depth=3`) + SMOTE, plus the full preprocessing pipeline.
- `Model/model_metadata.json` — selected threshold, business assumptions, OOF
  metrics, test metrics, risk bands, versions, and seed. `predict.py` reads the
  threshold and risk-band boundaries from this file.

### Batch scoring

```bash
python src/predict.py --input Dataset/IT_customer_churn.csv --output churn_scores.csv
python src/predict.py --input new_customers.csv --output scores.csv --threshold 0.55
```

Threshold defaults to the tuned value in the metadata; `--threshold` overrides it
and must be between 0 and 1.

Output columns: `churn_probability`, `churn_prediction`, `risk_band`
(`low` < 0.30 · `medium` < 0.60 · `high`).

Example output:

```text
Threshold: 0.405
Scored 7,043 customers -> churn_scores.csv
Flagged as churn risk: 2876 (40.8%)
Risk bands: {'low': 3558, 'medium': 1570, 'high': 1915}
```

### Random seed and dataset

- `random_state=42` for the split and all estimators.
- Dataset: IBM Telco Customer Churn, 7,043 rows, 20 columns.

### Dashboard, tests, explainability

```bash
streamlit run app.py      # interactive dashboard
pytest -q                 # scoring + CLI tests
python src/explain.py     # permutation importance + SHAP outputs
```

---

## 8. Project Structure

```text
telecom-churn-detection/
├── Dataset/
│   └── IT_customer_churn.csv        # Raw dataset (7,043 rows)
├── Model/
│   ├── churn.ipynb                  # Full pipeline notebook
│   ├── best_model.joblib            # Trained pipeline (committed, 624 KB)
│   └── model_metadata.json          # Threshold, assumptions, metrics, versions
├── src/
│   ├── predict.py                   # Batch scoring CLI
│   └── explain.py                   # Permutation importance + SHAP
├── tests/
│   └── test_predict.py              # Scoring + CLI tests
├── reports/
│   ├── figures/                     # Exported charts
│   ├── cv_results_top10.csv
│   ├── test_results_top10.csv
│   ├── resampling_summary.csv
│   ├── permutation_importance.csv
│   └── shap_feature_importance.csv
├── docs/
│   └── TECHNICAL.md                 # This document
├── app.py                           # Streamlit dashboard
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

Only top-10 rows are exported to CSV; the full 16-combination results live in the
notebook.

---

## 9. Limitations

1. **Test-set reuse.** Earlier model comparisons used the test set, so the final
   test metrics are slightly optimistic. A fresh holdout is the clean fix.
2. **No feature engineering.** No tenure buckets, charge ratios, or service-count
   features yet.
3. **Uncalibrated probabilities.** Threshold is tuned (0.405) on out-of-fold
   predictions, but no reliability diagram or Brier score has been produced.
4. **F1-based selection.** Business cost is not the optimization objective.
5. **Small hyperparameter grid.** No XGBoost/LightGBM and no `class_weight`
   comparison.
6. **No CI and only lightweight tests.** `pytest` covers scoring, validation, and
   the CLI, but there is no GitHub Actions workflow and no test for the dashboard.
7. **SMOTE after one-hot encoding.** Synthetic samples can carry fractional dummy
   values; SMOTENC would be the more correct alternative for mixed data.

---

## Konclussion

**Business outcome:** The selected model (Gradient Boosting + SMOTE) with a tuned threshold of 0.405 identifies 80% of customers who will churn, while keeping the contact workload at about 40% of the test base. This means the retention team can prioritize their calls to the highest-risk customers rather than contacting everyone.

**Why this matters:** In the test set, the model caught 299 out of 374 actual churners (80% recall). Compared to a simple baseline that contacts 318 people and catches only 209 churners, this model catches 90 more churners even though it contacts 265 more people. Under the assumptions of $500 customer value, $20 per contact, and 25% retention success rate, the expected net benefit is about $25.7K.

**Decision rule:** Call customers with a churn probability above 0.405. This keeps the campaign within roughly 40% of the customer base while catching most who will leave.

**Caveats:** The dataset is a public snapshot (7,043 customers), probabilities are not yet calibrated, and the test set was already used earlier in the project so these scores are slightly optimistic. A fresh holdout would give cleaner numbers. Also, "recall" is the key metric here — missing a churner is far more costly than an extra phone call.

---

## 10. Changelog

- **2026-12-07** — Added Streamlit dashboard (`app.py`), SHAP + permutation
  importance (`src/explain.py`), and pytest coverage for scoring and the CLI.
- **2026-12-07** — Added threshold optimization on out-of-fold predictions with a
  40% contact-capacity limit (selected threshold **0.405**). Threshold and business
  assumptions are stored in `Model/model_metadata.json`; `src/predict.py` now reads
  them and validates the CLI threshold. Headline metrics updated.
- **2026-12-07** — Model selection moved to cross-validation F1. Test set is now
  used only for final evaluation. README rewritten for a general audience.
- **2026-12-07** — Fix `TotalCharges` dtype: now numeric (median imputation)
  instead of one-hot. All results, tables, and README updated.
  - Before: column read as `object` because of 11 blanks → treated as categorical
    and one-hot encoded.
  - After: 4 numeric, 15 categorical features. Best model changed from
    GradientBoosting + RandomUnderSampler (F1 0.6300) to GradientBoosting + SMOTE
    (F1 0.6254).
- **2026-12-07** — Added figure/table exports to `reports/`, `requirements.txt`,
  `.gitignore`, `LICENSE`.

---

## 11. Tech Stack

pandas · numpy · scikit-learn · imbalanced-learn · matplotlib · seaborn · joblib ·
shap · streamlit · pytest · Jupyter

## 12. License

Code: [MIT](../LICENSE). Dataset: IBM, published on Kaggle — see the source page
for terms.
