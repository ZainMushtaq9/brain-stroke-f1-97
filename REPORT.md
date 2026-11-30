# Brain Stroke Prediction — F1-Score 97%

## Complete Report — Repo 10 of the GitHub 200-Notebooks Project

**Notebook:** `brain-stroke-f1-97.ipynb` (46 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42 (SMOTE `random_state=42`, Random Forest `random_state=42`; train/test split `random_state=3`, as in the source)

**What changed in this rebuild:**
training and results are identical to the checked baseline — same preprocessing
(binary encoding, one-hot encoding), same SMOTE step, same split (75/25,
`random_state=3`), same single model (Random Forest, `n_estimators=100`,
`class_weight='balanced'`) and the same verified numbers. Only the variable
names were renamed consistently throughout the notebook, and 30 EDA cells
(EDA 1–30) were added. No new models were added and nothing in the training
pipeline was changed.

**No-markdown rebuild (user rule):** the notebook is 46 code cells only
(0 markdown cells), each EDA code cell starting with a short `print("EDA N")`
line. It was re-executed end-to-end and the results are unchanged
(accuracy 0.9662, F1 macro 0.9662, F1 stroke class 0.9659).

**Read the headline honestly:** the source title says "F1-Score 97%". That
97% is the **F1 score** (0.966, rounded), **not** accuracy. Accuracy is a
separate number: **0.9662 (96.62%)** in this reproduction. This report keeps
the two apart everywhere, and reports precision and recall for the stroke
class alongside them.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/sinaraeisadigh/brain-stroke-prediction-f1-score-97/log?scriptVersionId=199492202 |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/10-brain-stroke-f1-97/brain-stroke-prediction-f1-score-97.ipynb` (6.6 KB, as downloaded) |
| Author | Sina Raeisadigh (Kaggle username sinaraeisadigh) |
| Published | 2024-10-04 |
| License | Apache 2.0 |
| Dataset used by the source | Brain Stroke Dataset (`/kaggle/input/brain-stroke-dataset/brain_stroke.csv`) |
| Models in the source | Random Forest only (`n_estimators=100`, `class_weight='balanced'`), after SMOTE |

**Attribution:** This repo is a reproduction and extension of the Kaggle notebook above.
The original work is by Sina Raeisadigh, licensed under Apache 2.0. The new notebook,
the 30-cell EDA, the validation tables and this report are new work built on it.
The source notebook is kept unchanged in `_source-archive/10-brain-stroke-f1-97/` for audit
only; it is not part of this repo folder.

**Important note on the source file:** The downloaded source `.ipynb` contains
**16 cells (5 markdown, 11 code) and 0 stored outputs** (all execution counts
are empty). That means **no accuracy, F1 or other result can be read from the
file itself** — there is no claimed number written in the file to copy.
The "claimed" numbers in Section 5 therefore come from outside the file: the
notebook's title on its Kaggle page ("Brain Stroke Prediction F1-Score 97%")
and its Kaggle run log (accuracy 96.66%, as supplied with this task).
Nothing in this report is copied from a claim that does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cells 0–1:** imports (pandas, scikit-learn, imbalanced-learn SMOTE). `StandardScaler` is imported but never used.
- **Cell 3:** loads the data — `/kaggle/input/brain-stroke-dataset/brain_stroke.csv`.
- **Cell 4:** first look at the data (`head()`).
- **Cell 5:** binary encoding — `ever_married` Yes→1/No→0, `gender` Female→1/other→0.
- **Cell 6:** one-hot encoding (`get_dummies`) of `work_type`, `Residence_type`, `smoking_status`.
- **Cells 8–9:** features/target split, then **SMOTE on the whole dataset, before the train/test split**.
- **Cell 10:** train/test split (75/25, `random_state=3`) on the SMOTE-resampled data.
- **Cells 11, 13:** Random Forest (`n_estimators=100`, `random_state=42`, `class_weight='balanced'`), fitted on the training set.
- **Cell 15:** predictions, accuracy, classification report, confusion matrix on the test set.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Brain Stroke Dataset |
| Kaggle dataset | https://www.kaggle.com/datasets/jillanisofttech/brain-stroke-dataset (file `brain_stroke.csv`; license DbCL-1.0) — this is the dataset whose file name matches the source notebook's input path exactly. The better-known `fedesoriano/stroke-prediction-dataset` is the same underlying data plus an `id` column and 129 rows with missing BMI; it was **not** used. |
| Local copy in this repo | `data/brain_stroke.csv` (4,981 rows, 279 KB, downloaded with the Kaggle CLI) |
| Rows | **4,981** |
| Columns | **11** — gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status, **stroke** (target) |
| Target | `stroke`: 0 = no stroke, 1 = stroke |
| Target distribution | 0: **4,733 (95.02%)**; 1: **248 (4.98%)**. The data is severely imbalanced — strokes are only about 1 in 20 patients. |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** (this cleaned copy already drops the rows with missing BMI that the raw 5,110-row version contains) |
| After encoding | **17 features** (7 numeric/binary + 10 one-hot columns) |
| After SMOTE (before split) | **9,466 rows** — 4,733 per class |
| Train / test split | 75/25, `random_state=3`, on the SMOTE-resampled data → train **7,099** (3,554 no-stroke, 3,545 stroke), test **2,367** (1,179 no-stroke, 1,188 stroke) |

### Categorical values

| Column | Values (count) |
|---|---|
| gender | Female 2,907; Male 2,074 |
| ever_married | Yes 3,280; No 1,701 |
| work_type | Private 2,860; Self-employed 804; children 673; Govt_job 644 |
| Residence_type | Urban 2,532; Rural 2,449 |
| smoking_status | never smoked 1,838; Unknown 1,500; formerly smoked 867; smokes 776 |
| hypertension | 0: 4,502; 1: 479 |
| heart_disease | 0: 4,706; 1: 275 |

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):

| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| age | 43.42 | 22.66 | 0.08 | 25 | 45 | 61 | 82 |
| hypertension | 0.10 | 0.29 | 0 | 0 | 0 | 0 | 1 |
| heart_disease | 0.06 | 0.23 | 0 | 0 | 0 | 0 | 1 |
| avg_glucose_level | 105.94 | 45.08 | 55.12 | 77.23 | 91.85 | 113.86 | 271.74 |
| bmi | 28.50 | 6.79 | 14.0 | 23.7 | 28.1 | 32.6 | 48.9 |
| stroke | 0.05 | 0.22 | 0 | 0 | 0 | 0 | 1 |

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the data (`eda_df`), so they cannot change the training
data or the results.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 4,981 rows × 11 columns; 5 numeric, 6 categorical |
| 2 | First 10 rows | `head(10)` | Real patient records; age, glucose and BMI vary widely |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean age ≈ 43, mean glucose ≈ 106, mean BMI ≈ 28.5; glucose max 271.74 |
| 5 | Target balance | Counts, % and bar chart | 4,733 no-stroke (95.02%) vs 248 stroke (4.98%) — severely imbalanced |
| 6 | Missing values and duplicates | Literal NaNs and duplicate counts | 0 literal NaNs in every column; 0 duplicated rows |
| 7 | Unique values per column | Unique counts and values | gender 2, ever_married 2, work_type 4, Residence_type 2, smoking_status 4; age 0.08–82 |
| 8 | Histograms of all features | 6 histograms | Age is spread across 0–82; glucose and BMI right-skewed |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 3 boxplots | Glucose: 602 outliers (12.09%); BMI: 43 (0.86%); age: 0. Outliers kept — they are real values |
| 10 | Correlation matrix (numbers) + ranked correlation with stroke | Full correlation table + ranked bar chart | Age–stroke 0.2465, heart_disease–stroke 0.1346, glucose–stroke 0.1332, hypertension–stroke 0.1320, BMI–stroke 0.0569 |
| 11 | Correlation heatmap | Heatmap of the same matrix | No two features are strongly correlated (all \|r\| < 0.38); age–BMI 0.37 is the largest |
| 12 | Age distribution by stroke | Histograms + KDE by stroke | Stroke patients are much older (median ≈ 68 vs ≈ 42) |
| 13 | Glucose distribution by stroke | Histograms + KDE by stroke | Stroke median glucose ≈ 132 vs ≈ 105; long right tail in both groups |
| 14 | BMI distribution by stroke | Histograms + KDE by stroke | Stroke median BMI ≈ 30 vs ≈ 28; heavy overlap |
| 15 | Age vs glucose by stroke | Scatter plot, coloured by stroke | Stroke cases concentrate at older ages and higher glucose; no clean dividing line |
| 16 | Age vs BMI by stroke | Scatter plot, coloured by stroke | Stroke cases concentrate at older ages; BMI alone does not separate the classes |
| 17 | Boxplot — age by stroke | Boxplot | Stroke box sits far higher — age is the best single feature |
| 18 | Boxplot — glucose by stroke | Boxplot | Glucose higher for stroke patients, but boxes overlap |
| 19 | Group means by stroke | Mean per feature, both groups | Stroke mean age 67.82 vs 42.14 (+25.68); glucose 132.18 vs 104.57 (+27.61); BMI 30.19 vs 28.41 (+1.78); hypertension 0.266 vs 0.087; heart_disease 0.190 vs 0.048 |
| 20 | Pair relationships | Pair plot (age, glucose, BMI) | Age separates the groups best; other features help only in combination |
| 21 | Gender vs stroke rate | Rate table + chart | Male 0.052 (n=2,074); Female 0.048 (n=2,907) — almost no difference |
| 22 | Hypertension vs stroke rate | Rate table + chart | Hypertension 0.138 (n=479) vs no hypertension 0.040 (n=4,502) — 3.4× higher |
| 23 | Heart disease vs stroke rate | Rate table + chart | Heart disease 0.171 (n=275) vs none 0.043 (n=4,706) — 4.0× higher |
| 24 | Ever married vs stroke rate | Rate table + chart | Married 0.067 (n=3,280) vs never married 0.017 (n=1,701) — mostly an age proxy |
| 25 | Work type vs stroke rate | Rate table + chart | Self-employed 0.081; Private 0.052; Govt_job 0.051; children 0.003 (n=673, only 2 strokes) |
| 26 | Residence type vs stroke rate | Rate table + chart | Urban 0.053 (n=2,532) vs Rural 0.046 (n=2,449) — almost no difference |
| 27 | Smoking status vs stroke rate | Rate table + chart | Formerly smoked 0.081; smokes 0.054; never smoked 0.048; Unknown 0.031 |
| 28 | Age bands vs stroke rate | Bands + rate table and chart | 0–18: 0.002 (n=880); 19–30: 0.000 (n=640); 31–45: 0.010 (n=1,018); 46–60: 0.051 (n=1,149); 61–75: 0.098 (n=830); 76+: 0.207 (n=464) |
| 29 | Glucose bins vs stroke rate | Bands + rate table and chart | ≤90: 0.038 (n=2,343); 91–120: 0.037 (n=1,557); 121–160: 0.030 (n=439); 161–200: 0.145 (n=227); 200+: 0.133 (n=415) |
| 30 | BMI categories vs stroke rate | Categories + rate table and chart | Underweight 0.003 (n=332); Normal 0.030 (n=1,261); Overweight 0.067 (n=1,500); Obese 0.057 (n=1,888) |

**Main EDA conclusions:** Age dominates everything — stroke patients average
67.8 years vs 42.1 for non-stroke patients, and the stroke rate rises from
0% at ages 19–30 to 20.7% at 76+. Hypertension (13.8% vs 4.0%) and heart
disease (17.1% vs 4.3%) multiply the rate roughly 3–4×. Glucose matters
mainly above 160 (14.5% vs ~3.7% below 120). Gender and residence barely
matter. The target is severely imbalanced (4.98% strokes), which is why the
source uses SMOTE — and why the test scores in Section 5 must be read with
the leakage warning in Section 8.

---

## 4. Models

One model only, exactly as in the source. No tuning was done in the source
and none was added here.

| Model | Settings | Features |
|---|---|---|
| Random Forest | `n_estimators=100`, `random_state=42`, `class_weight='balanced'` | 17 encoded features (7 numeric/binary + 10 one-hot), unscaled |

Preprocessing, in source order (kept unchanged):

1. Binary encoding: `ever_married` Yes→1/No→0; `gender` Female→1/other→0.
2. One-hot encoding (`get_dummies`, `drop_first=False`) of `work_type`, `Residence_type`, `smoking_status` → 17 features.
3. **SMOTE (`random_state=42`) on the whole dataset, before the split** — 4,981 rows → 9,466 rows (4,733 per class).
4. Train/test split, 75/25, `random_state=3` — train 7,099, test 2,367.

`StandardScaler` is imported in the source but never used; it is kept imported
and unused here too, so the pipeline stays identical.

---

## 5. Results — claimed vs reproduced

**Read this table carefully — F1 and accuracy are different numbers.**
The source file has no stored outputs, so the "Claimed" column comes from the
Kaggle page title and run log, not from the file: the title claims F1 97%
(0.97), and the run log reports accuracy 96.66%. The "Reproduced" column is
what this project actually measured by running the code
(test set n=2,367, on SMOTE-balanced data).

| Metric | Claimed (Kaggle title / run log) | Reproduced (this run) |
|---|---|---|
| F1 (macro) | **0.97** (title: "F1-Score 97%") | **0.9662** |
| F1 (stroke class, 1) | — (not stated separately) | **0.9659** |
| F1 (weighted) | — | 0.9662 |
| Accuracy | **0.9666 (96.66%)** (run log) | **0.9662 (96.62%)** |
| Precision (stroke class, 1) | — | **0.9784** |
| Recall (stroke class, 1) | — | **0.9537** |
| ROC-AUC | — | **0.9930** |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** the reproduction matches the claim almost exactly.
Accuracy differs by 0.04 percentage points — exactly **one test row**
(1/2,367 = 0.042%) — most likely a scikit-learn version difference between
the 2024 Kaggle run and this environment (sklearn 1.9.1 here). The F1 of
0.9662 rounds to 0.97 at two decimals, so the title's "97%" is a rounded F1,
not accuracy — and it is **not** 97% accuracy. Precision and recall for the
stroke class are both high on this balanced test set (0.9784 / 0.9537), but
remember the test set is SMOTE-balanced: see the warning in Section 8.

---

## 6. Model validation

### 6.1 5-fold cross-validation (resampled training set, n=7,099)

StratifiedKFold, 5 splits, shuffle, seed 42. Full table: `outputs/tables/cv_table.csv`.

| Model | CV F1 (macro) mean ± std | CV F1 scores | CV Accuracy mean | CV Accuracy scores |
|---|---|---|---|---|
| Random Forest | 0.9677 ± 0.0046 | 0.9725, 0.9711, 0.9697, 0.9598, 0.9655 | 0.9677 | 0.9725, 0.9711, 0.9697, 0.9599, 0.9655 |

**Reading:** CV agrees closely with the test set (F1 0.9677 vs 0.9662) and is
stable across folds (std 0.0046). Both CV and the test score run on
SMOTE-resampled data, so both carry the same optimism as the headline score.

### 6.2 Confusion matrix (test set, n=2,367; rows = true, columns = predicted)

| Model | [[TN, FP], [FN, TP]] |
|---|---|
| Random Forest | [[1154, 25], [55, 1133]] |

Chart: `outputs/figures/confusion_matrix.png`.
Of 1,188 true stroke cases in the (balanced) test set, 1,133 are caught and
55 missed; of 1,179 non-stroke cases, 25 are false alarms.

### 6.3 ROC-AUC

| Model | ROC-AUC |
|---|---|
| Random Forest | **0.9930** |

Chart: `outputs/figures/roc_curve.png`. The curve sits far above chance (0.5).

### 6.4 Classification report (test set)

Full table: `outputs/tables/classification_report.csv`.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Random Forest | No stroke (0) | 0.9545 | 0.9788 | 0.9665 | 1,179 |
| Random Forest | Stroke (1) | 0.9784 | 0.9537 | 0.9659 | 1,188 |

**Key point:** on this balanced test set, recall for the stroke class is
0.9537 — the model misses 4.6% of stroke cases *in the test set as built*.
That number does **not** transfer to the original 5% stroke rate, where the
same model would face ~19 non-stroke patients for every stroke patient and
its precision would be far lower. See Section 8.

### 6.5 Feature importance

Random Forest feature importance (full table: `outputs/tables/feature_importance.csv`):
age 0.3166, avg_glucose_level 0.1158, bmi 0.0794, work_type_Private 0.0560,
work_type_Self-employed 0.0555, Residence_type_Rural 0.0548,
Residence_type_Urban 0.0525, smoking_status_formerly smoked 0.0517,
smoking_status_never smoked 0.0393, gender 0.0349, work_type_Govt_job 0.0341,
smoking_status_smokes 0.0326, smoking_status_Unknown 0.0318,
ever_married 0.0143, heart_disease 0.0107, hypertension 0.0104,
work_type_children 0.0095.
Chart: `outputs/figures/feature_importance.png`.

Age alone carries almost a third of the importance (0.3166) — nearly three
times the next feature (glucose, 0.1158). Note the one-hot columns split
their importance across dummies, so individual dummy values look small even
though the underlying variable matters; hypertension and heart_disease look
unimportant here (0.0104 / 0.0107) despite their large EDA rate differences,
because age already carries much of their signal.

### 6.6 Learning curve (Random Forest)

Chart: `outputs/figures/learning_curve_rf.png`. Training F1 (macro) is
1.0000 at every training size (0.9999 at full size) while validation F1 rises
from 0.9127 (473 examples) to 0.9676 (4,732 examples) — the model memorises
the training data (as Random Forests do) and validation keeps improving with
more data, with gains flattening at the end.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (27 files)

| File | Content |
|---|---|
| `eda05_target_balance.png` | Target bar chart (4,733 vs 248) |
| `eda08_histograms.png` | Histograms of all numeric features |
| `eda09_boxplots.png` | Boxplots of age, glucose, BMI |
| `eda10_feature_stroke_corr.png` | Ranked correlation of each feature with stroke |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_age_by_stroke.png` | Age distribution by stroke |
| `eda13_glucose_by_stroke.png` | Glucose distribution by stroke |
| `eda14_bmi_by_stroke.png` | BMI distribution by stroke |
| `eda15_age_vs_glucose.png` | Age vs glucose, coloured by stroke |
| `eda16_age_vs_bmi.png` | Age vs BMI, coloured by stroke |
| `eda17_age_box_by_stroke.png` | Boxplot, age by stroke |
| `eda18_glucose_box_by_stroke.png` | Boxplot, glucose by stroke |
| `eda20_pairplot.png` | Pair plot (age, glucose, BMI) |
| `eda21_gender_stroke_rate.png` | Stroke rate by gender |
| `eda22_hypertension_stroke_rate.png` | Stroke rate by hypertension |
| `eda23_heart_disease_stroke_rate.png` | Stroke rate by heart disease |
| `eda24_ever_married_stroke_rate.png` | Stroke rate by ever married |
| `eda25_work_type_stroke_rate.png` | Stroke rate by work type |
| `eda26_residence_stroke_rate.png` | Stroke rate by residence type |
| `eda27_smoking_status_stroke_rate.png` | Stroke rate by smoking status |
| `eda28_age_bands.png` | Stroke rate by age band |
| `eda29_glucose_bins.png` | Stroke rate by glucose band |
| `eda30_bmi_categories.png` | Stroke rate by BMI category |
| `confusion_matrix.png` | Confusion matrix, Random Forest |
| `roc_curve.png` | ROC curve, Random Forest (AUC 0.9930) |
| `feature_importance.png` | Random Forest feature importance |
| `learning_curve_rf.png` | Random Forest learning curve (F1 macro) |

### Tables — `outputs/tables/` (21 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Stroke counts and percentages |
| `missing_counts.csv` | Literal NaNs per column (all 0) |
| `outliers_iqr.csv` | IQR outlier counts per numeric feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `feature_stroke_corr.csv` | Ranked correlation of each feature with stroke |
| `group_means_by_stroke.csv` | Mean per feature, by stroke, with difference |
| `eda21_gender_stroke_rate.csv` | Stroke rate by gender |
| `eda22_hypertension_stroke_rate.csv` | Stroke rate by hypertension |
| `eda23_heart_disease_stroke_rate.csv` | Stroke rate by heart disease |
| `eda24_ever_married_stroke_rate.csv` | Stroke rate by ever married |
| `eda25_work_type_stroke_rate.csv` | Stroke rate by work type |
| `eda26_residence_stroke_rate.csv` | Stroke rate by residence type |
| `eda27_smoking_status_stroke_rate.csv` | Stroke rate by smoking status |
| `eda28_age_bands.csv` | Patient counts and stroke rate by age band |
| `eda29_glucose_bins.csv` | Patient counts and stroke rate by glucose band |
| `eda30_bmi_categories.csv` | Patient counts and stroke rate by BMI category |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — Random Forest |
| `cv_table.csv` | 5-fold CV F1 and accuracy |
| `classification_report.csv` | Precision, recall, F1 per class |
| `feature_importance.csv` | Random Forest feature importance |

### Other files in this folder

| File | Content |
|---|---|
| `brain-stroke-f1-97.ipynb` | **The new notebook** — 46 code cells, 0 markdown cells, executed, no errors |
| `brain-stroke-prediction-f1-score-97.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/10-brain-stroke-f1-97/` for audit only |
| `data/brain_stroke.csv` | The dataset (4,981 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **SMOTE before the split — the headline scores are optimistic.** The
   source applies SMOTE to the whole dataset and *then* splits. Synthetic
   stroke rows are built from real stroke patients, so near-copies of test
   patients can sit in the training set. The correct order is split first,
   SMOTE only on the training set. This was kept as-is because the task is a
   faithful reproduction, but the 0.9662 accuracy / 0.9662 F1 must not be
   quoted as honest held-out performance. A leak-free re-run would score
   lower.
2. **The test set is not the real population.** After SMOTE the test set is
   ~50% stroke; the original data is 4.98% stroke. Precision, recall and
   accuracy measured on a 50/50 test set do not describe performance on
   real patients, where a 5% false-positive rate would produce far more
   false alarms than true strokes.
3. **"97%" is F1, not accuracy.** The title rounds F1 0.9662 to 97%. Accuracy
   is 96.62% — a different number that happens to be close. Quoting 97%
   accuracy would be wrong.
4. **Accuracy differs from the run log by one test row.** Reproduced 96.62%
   vs logged 96.66% (1/2,367). The source file has no stored outputs, so the
   log figure cannot be checked in the file; the gap is consistent with a
   scikit-learn version difference.
5. **Small minority class.** Only 248 real stroke patients. SMOTE creates
   4,485 synthetic ones; the model has effectively seen 248 real stroke
   patterns, not 4,733.
6. **Age dominates and confounds.** "Ever married" and "self-employed" look
   predictive mainly because they track age. The model leans on age
   (importance 0.3166) and would do badly on age-matched patients.
7. **No calibration, no threshold tuning, no external test set.** The 0.5
   decision threshold was not tuned, and no separate hospital or population
   was used to check the model.
8. **Not a medical device.** This is a learning / portfolio notebook. It must
   not be used to diagnose stroke risk or to make treatment decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 10-brain-stroke-f1-97

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, imbalanced-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  brain-stroke-f1-97.ipynb \
  --output brain-stroke-f1-97.ipynb \
  --ExecutePreprocessor.timeout=600
```

The notebook reads `data/brain_stroke.csv` if present; if the file is missing
it looks for the Kaggle input path `/kaggle/input/brain-stroke-dataset/brain_stroke.csv`,
otherwise it stops with the Kaggle dataset URL
(https://www.kaggle.com/datasets/jillanisofttech/brain-stroke-dataset).
Running it regenerates all files under `outputs/figures/` and `outputs/tables/`.
Runtime is about 2 minutes on a quiet machine; it took ~13 minutes here
because the VM was running many parallel jobs (load average ~32 at the time).

---

## 10. License / attribution

- **Source notebook** (Sina Raeisadigh, Kaggle, published 2024-10-04):
  Apache License 2.0. Source: https://www.kaggle.com/code/sinaraeisadigh/brain-stroke-prediction-f1-score-97
- **Dataset:** Brain Stroke Dataset, Kaggle `jillanisofttech/brain-stroke-dataset`
  (DbCL-1.0), file `brain_stroke.csv`.
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source. If you reuse this notebook, please credit the original Kaggle
  author (Sina Raeisadigh) and link the source notebook above.
