# Customer Churn Prediction — Pipeline with Resampling

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.14-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

Prediksi customer churn untuk perusahaan telekomunikasi dengan pipeline scikit-learn yang bebas data leakage, plus benchmark 4 strategi resampling: **No Resampling**, **SMOTE**, **RandomUnderSampler**, **SMOTEENN**.

End-to-end telecom churn prediction with a leakage-free scikit-learn pipeline and a benchmark of 4 resampling strategies: **No Resampling**, **SMOTE**, **RandomUnderSampler**, **SMOTEENN**.

**Best model:** Gradient Boosting + SMOTE — Test F1 **0.6254** · Recall **0.7166** · ROC AUC **0.8413**

![Test F1 heatmap](reports/figures/06_test_f1_heatmap.png)

---

## Daftar Isi / Contents

- [Ringkasan Hasil](#ringkasan-hasil--results-at-a-glance)
- [Struktur Proyek](#struktur-proyek--project-structure)
- [Dataset](#dataset)
- [Metodologi](#metodologi--methodology)
- [Hasil Lengkap](#hasil-lengkap--full-results)
- [Dampak Bisnis](#dampak-bisnis--business-impact)
- [Cara Menjalankan](#cara-menjalankan--how-to-run)
- [Keterbatasan](#keterbatasan--limitations)
- [Lisensi](#lisensi--license)

---

## Ringkasan Hasil / Results at a Glance

| Model | Resampling | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| **GradientBoosting** | **SMOTE** | 0.7722 | 0.5549 | 0.7166 | **0.6254** | **0.8413** |
| RandomForest | SMOTE | 0.7516 | 0.5218 | 0.7674 | 0.6212 | 0.8331 |
| RandomForest | RandomUnderSampler | 0.7459 | 0.5141 | 0.7807 | 0.6200 | 0.8400 |
| LogisticRegression | RandomUnderSampler | 0.7424 | 0.5095 | 0.7861 | 0.6183 | 0.8427 |
| GradientBoosting | RandomUnderSampler | 0.7410 | 0.5078 | 0.7834 | 0.6162 | 0.8390 |
| LogisticRegression | No Resampling | 0.8055 | **0.6572** | 0.5588 | 0.6040 | 0.8419 |

**Baca ini / read this:** akurasi tertinggi (0.8055) datang dari model **tanpa** resampling — tapi model itu melewatkan **44% churner**. Untuk kasus churn, recall lebih penting daripada akurasi.

The highest accuracy (0.8055) comes from the **no-resampling** model — yet it misses **44% of churners**. For churn, recall matters more than accuracy.

---

## Struktur Proyek / Project Structure

```
Project1_ChurnDetection/
├── Dataset/
│   └── IT_customer_churn.csv                  # Raw dataset (7,043 rows)
├── Model/
│   ├── churn.ipynb   # Full pipeline notebook
│   └── best_model.joblib # Trained pipeline (GradientBoosting + SMOTE)
├── src/
│   └── predict.py                             # Batch scoring CLI
├── reports/
│   ├── figures/                               # Exported plots (embedded in README)
│   │   ├── 01_class_distribution.png
│   │   ├── 02_outliers_boxplots.png
│   │   ├── 03_cv_metrics_by_model.png
│   │   ├── 04_cv_f1_heatmap.png
│   │   ├── 05_test_metrics_by_model.png
│   │   ├── 06_test_f1_heatmap.png
│   │   ├── 07_confusion_matrix.png
│   │   ├── 08_roc_curves.png
│   │   └── 09_recall_precision_tradeoff.png
│   ├── cv_results_top10.csv
│   ├── test_results_top10.csv
│   └── resampling_summary.csv
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

Model artifact `Model/best_model.joblib` (624 KB) di-commit agar bisa langsung dipakai tanpa menjalankan notebook.
The model artifact (624 KB) is committed so it can be used without re-running the notebook.

---

## Dataset

**Sumber / Source:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (dataset publik, 7,043 pelanggan).

- **Baris / Rows:** 7,043
- **Kolom / Columns:** 20 (19 fitur + target `Churn`)
- **Distribusi kelas:** No = 5,174 (73.46%) · Yes = 1,869 (26.54%)
- **Rasio imbalance:** 2.77 : 1
- **Nilai kosong:** `TotalCharges` punya 11 nilai kosong → dikonversi dengan `pd.to_numeric(..., errors='coerce')` sebelum split, lalu diimputasi median **di dalam** pipeline.

| Kategori | Kolom |
|---|---|
| Demografi | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Layanan | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Akun | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod` |
| Tagihan | `MonthlyCharges`, `TotalCharges` |
| Target | `Churn` (`Yes`/`No`) |

Fitur numerik setelah cleaning: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges` (4). Kategorikal: 15.

![Class distribution](reports/figures/01_class_distribution.png)

---

## Metodologi / Methodology

### 5 Langkah / 5 Steps

**1. Split dulu, preprocessing kemudian**
`train_test_split(test_size=0.2, stratify=y, random_state=42)` → train 5,634 · test 1,409 · churn rate 26.54% di keduanya.

**2. EDA hanya pada data latih**
Distribusi kelas, boxplot outlier. Test set tidak disentuh sampai evaluasi akhir.

**3. Preprocessing di dalam pipeline**

| Tipe | Transformasi |
|---|---|
| Numerik (4) | `SimpleImputer(median)` → `StandardScaler` |
| Kategorikal (15) | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown='ignore')` |

**4. Resampling + tuning, aman dari leakage**
Resampler (`SMOTE`/`RandomUnderSampler`/`SMOTEENN`) diletakkan **di dalam** `ImbPipeline`, sehingga hanya diterapkan pada fold latih saat cross-validation — bukan pada seluruh dataset sebelum split.

- Model: `LogisticRegression`, `RandomForest`, `GradientBoosting`, `KNN`
- `GridSearchCV`: 5-fold, multi-metric (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`), `refit='f1'`
- Total kombinasi: 4 model × 4 resampling = **16**

| Model | Grid |
|---|---|
| LogisticRegression | `C ∈ {0.1, 1}` |
| RandomForest | `n_estimators ∈ {50, 100}`, `max_depth ∈ {5, 10}` |
| GradientBoosting | `n_estimators ∈ {50, 100}` |
| KNN | `n_neighbors ∈ {3, 5, 7}` |

**5. Evaluasi pada test set**
Semua 16 model di-refit dengan parameter terbaik, lalu diukur pada test set yang belum pernah dilihat model.

---

## Hasil Lengkap / Full Results

### Cross-Validation (top 5 by F1)

| Model | Resampling | CV F1 | CV Recall | CV Precision | CV ROC AUC |
|---|---|---|---|---|---|
| GradientBoosting | SMOTE | 0.6335 | 0.7231 | 0.5639 | 0.8456 |
| LogisticRegression | SMOTE | 0.6334 | 0.7987 | 0.5249 | 0.8451 |
| GradientBoosting | RandomUnderSampler | 0.6282 | 0.7906 | 0.5212 | 0.8439 |
| RandomForest | SMOTE | 0.6278 | 0.7619 | 0.5344 | 0.8409 |
| LogisticRegression | RandomUnderSampler | 0.6273 | 0.7933 | 0.5188 | 0.8439 |

Data lengkap: [`reports/cv_results_top10.csv`](reports/cv_results_top10.csv)

![CV F1 heatmap](reports/figures/04_cv_f1_heatmap.png)

![CV metrics by model](reports/figures/03_cv_metrics_by_model.png)

### Test Set (top 5 by F1)

| Model | Resampling | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| **GradientBoosting** | **SMOTE** | 0.7722 | 0.5549 | 0.7166 | **0.6254** | 0.8413 |
| RandomForest | SMOTE | 0.7516 | 0.5218 | 0.7674 | 0.6212 | 0.8331 |
| RandomForest | RandomUnderSampler | 0.7459 | 0.5141 | 0.7807 | 0.6200 | 0.8400 |
| LogisticRegression | RandomUnderSampler | 0.7424 | 0.5095 | 0.7861 | 0.6183 | 0.8427 |
| GradientBoosting | RandomUnderSampler | 0.7410 | 0.5078 | 0.7834 | 0.6162 | 0.8390 |

Data lengkap: [`reports/test_results_top10.csv`](reports/test_results_top10.csv)

![Test metrics by model](reports/figures/05_test_metrics_by_model.png)

### Confusion Matrix — Best Model

![Confusion matrix](reports/figures/07_confusion_matrix.png)

### ROC Curves

![ROC curves](reports/figures/08_roc_curves.png)

### Recall vs Precision Trade-off

![Trade-off](reports/figures/09_recall_precision_tradeoff.png)

### Efek Resampling / Resampling Effect

Nilai terbaik per teknik (test set):

| Resampling | F1 | Recall | Precision | ROC AUC |
|---|---|---|---|---|
| No Resampling | 0.6040 | 0.5749 | **0.6763** | 0.8466 |
| SMOTE | **0.6254** | 0.7941 | 0.5549 | 0.8413 |
| RandomUnderSampler | 0.6200 | 0.8182 | 0.5141 | 0.8427 |
| SMOTEENN | 0.6129 | **0.8797** | 0.4919 | 0.8367 |

Sumber: [`reports/resampling_summary.csv`](reports/resampling_summary.csv) (maksimum per metrik dalam tiap grup resampling, bukan selalu model yang sama).

**Kesimpulan:**
- Tanpa resampling: precision tertinggi (0.676) tapi recall terendah (0.575) → banyak churner lolos.
- Semua resampling menaikkan recall ke **0.79–0.88**, dengan precision turun ke **0.49–0.55**.
- **SMOTE** memberi F1 terbaik (0.6254) — kombinasi terbaik recall vs precision.
- **SMOTEENN** menangkap 88% churner, tapi 51% alarm palsu.
- **ROC AUC stabil 0.837–0.847** di semua teknik. Artinya kemampuan separasi model hampir sama; yang berubah adalah **letak threshold efektif** akibat distribusi kelas hasil resampling.

**Takeaway:** performa "rendah" (F1 0.63) bukan karena model buruk, tapi karena sinyal churn memang lemah + kelas tidak seimbang. ROC AUC 0.84 menunjukkan model cukup baik dalam memisahkan risiko; pilihan resampling menentukan trade-off biaya bisnis.

---

## Dampak Bisnis / Business Impact

Ilustrasi pada test set (1,409 pelanggan, 374 churner aktual):

| | Best model (GB + SMOTE) | Baseline (LR, no resampling) |
|---|---|---|
| Churner tertangkap (recall) | 268 dari 374 | 209 dari 374 |
| Pelanggan dihubungi | ~483 | ~318 |
| Pelanggan diselamatkan (asumsi 25% sukses) | ~67 | ~52 |
| Nilai dipertahankan (asumsi $500/pelanggan) | ~$33,500 | ~$26,100 |
| Biaya kampanye (asumsi $20/kontak) | ~$9,660 | ~$6,360 |
| **Net benefit** | **~$23,840** | **~$19,765** |

Asumsi di atas **ilustratif** — ganti dengan CLV, biaya retensi, dan success rate riil sebelum dipakai untuk keputusan. Model dengan F1 lebih rendah (baseline) menghasilkan net benefit lebih kecil di skenario ini karena churner yang terlewat jauh lebih mahal daripada kontak tambahan.

Assumptions above are **illustrative** — replace with real CLV, retention cost, and success rate. The lower-F1 baseline yields less net benefit here because missed churners cost far more than extra contacts.

---

## Cara Menjalankan / How to Run

```bash
cd Project1_ChurnDetection

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

jupyter lab Model/churn.ipynb
```

Jalankan **Restart & Run All**. Notebook membaca `Dataset/IT_customer_churn.csv` secara relatif, jadi **jalankan dari root folder proyek**.

Run **Restart & Run All**. The notebook reads `Dataset/IT_customer_churn.csv` with a relative path, so **launch it from the project root**.

**Output:** `Model/best_model.joblib` (GradientBoosting, `n_estimators=50`, `learning_rate=0.1`, `max_depth=3` + SMOTE).

### Quick scoring / Scoring batch

```bash
python src/predict.py --input Dataset/IT_customer_churn.csv --output churn_scores.csv
# lower the threshold to catch more churners (higher recall, more false alarms)
python src/predict.py --input new_customers.csv --output scores.csv --threshold 0.35
```

Output kolom: `churn_probability`, `churn_prediction`, `risk_band` (`low` < 0.30 · `medium` < 0.60 · `high`).

Contoh output:

```
Scored 7,043 customers -> churn_scores.csv
Flagged as churn risk: 2418 (34.3%)
Risk bands: {'low': 3558, 'medium': 1570, 'high': 1915}
```

Load model langsung:

```python
import joblib

model = joblib.load("Model/best_model.joblib")
proba = model.predict_proba(customer_df)[:, 1]
```

---

## Keterbatasan / Limitations

1. **Belum ada feature engineering** — belum ada fitur turunan seperti `tenure × MonthlyCharges`, rasio tagihan, atau tenure bucket.
2. **Threshold default 0.5** — belum dikalibrasi; Precision-Recall curve belum dianalisis. Untuk target recall bisnis tertentu, threshold tuning bisa menaikkan recall tanpa melatih ulang.
3. **Seleksi model memakai F1** — belum memakai biaya bisnis sebagai objective.
4. **Grid hyperparameter kecil** — belum dicoba XGBoost/LightGBM atau `class_weight='balanced'`.
5. **Hanya top-10 tersimpan sebagai CSV** — hasil lengkap 16 kombinasi ada di notebook.
6. **Belum ada unit test atau CI** — scoring tersedia lewat CLI (`src/predict.py`), belum ada API/UI.

1. **No feature engineering.**
2. **Default 0.5 threshold** — uncalibrated; no PR-curve analysis.
3. **Model selection uses F1** — not business cost.
4. **Small hyperparameter grid** — no XGBoost/LightGBM or `class_weight`.
5. **Only top-10 saved as CSV** — full 16-combination results live in the notebook.
6. **No unit tests or CI** — scoring ships as a CLI (`src/predict.py`), no API/UI yet.

---

## Changelog

- **2026-12-07** — Fix tipe data `TotalCharges`: sekarang numerik (imputasi median) alih-alih one-hot. Semua hasil, tabel, dan README diperbarui.
  - Sebelum: kolom dibaca `object` karena 11 nilai kosong → diperlakukan kategorikal dan di-one-hot.
  - Sesudah: 4 fitur numerik, 15 kategorikal; best model berubah dari GradientBoosting + RandomUnderSampler (F1 0.6300) ke GradientBoosting + SMOTE (F1 0.6254).
- **2026-12-07** — Tambah ekspor figure & tabel hasil ke `reports/`, `requirements.txt`, `.gitignore`, `LICENSE`.

---

## Tech Stack

pandas · numpy · scikit-learn · imbalanced-learn · matplotlib · seaborn · joblib · Jupyter

---

## Lisensi / License

Kode: [MIT](LICENSE). Dataset: milik IBM, dipublikasikan di Kaggle (lihat halaman sumber untuk ketentuan penggunaan).
Code: MIT. Dataset: IBM, published on Kaggle (see source page for terms).
