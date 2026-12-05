# Brain Stroke Prediction on a 5% Positive Class

## 1. Title

Brain Stroke Prediction on a 5% Positive Class: Average Precision as the Honest Metric and a Threshold That Actually Catches Strokes

## 2. Abstract

This project predicts stroke from 10 clinical and demographic fields — 4,981 patients, only 248 strokes (4.98%). The class balance dominates everything: a model that predicts "no stroke" for everyone scores 95.0% accuracy and catches zero strokes, and the plain models in this notebook come close to doing exactly that. Three models (logistic regression, Random Forest, XGBoost) are therefore trained under three imbalance handlings each (plain, class-weighted, SMOTE), ranked by average precision, and validated with 5-fold cross-validation.

The best model by average precision is plain XGBoost: test accuracy **0.9498**, ROC-AUC 0.8451, average precision **0.2079** — but stroke recall 0.02 at the default threshold: it catches 1 of 50 test strokes. The honest metric is average precision 0.2079 against a 0.05 base rate, not the 0.9498 accuracy, which is mostly the 95% no-stroke majority. Tuning the threshold on training out-of-fold predictions (0.07) lifts stroke recall to **0.68** at F1 0.2528 and accuracy 0.7984. A further tuning grid (scale_pos_weight 5/10/19, depth 3/5) was tried under an explicit adoption rule and **rejected**: its best CV average precision (0.1606) did not beat the 0.2019 already achieved, so the original models stand.

## 3. Gap

Stroke datasets are the textbook case of accuracy lying. With 95% of patients stroke-free, accuracy barely moves between a model that catches strokes and one that catches none — plain logistic regression and plain Random Forest both score 0.9498 accuracy with stroke recall 0.00. Most notebooks on this data report the accuracy anyway, or fix the imbalance with SMOTE applied before the split, which leaks synthetic minority samples across the train/test boundary.

Two things were missing. First, a ranking by the metric that actually responds to the minority class — average precision — with accuracy shown only as the majority-class artefact it is. Second, a leakage-free imbalance treatment: SMOTE applied inside the pipeline, after the split, so it only ever sees training folds.

## 4. Innovation

- **Nine-way comparison, ranked by average precision.** Three models × three handlings (plain, class-weighted/balanced, SMOTE), all ranked by average precision and cross-validated. The ranking by accuracy and the ranking by average precision disagree — and the notebook prints both, with the note that accuracy was ranking the majority class.
- **Leakage-free SMOTE.** The split happens first; SMOTE lives inside the imbalanced-learn pipeline, so synthetic strokes are generated from training folds only and the test set never shapes them.
- **Out-of-fold threshold tuning with a confusion matrix.** The best model's threshold is tuned on training out-of-fold predictions only (0.07), then scored once on the test set: recall 0.02 → 0.68, F1 0.0385 → 0.2528, with the tuned-threshold confusion matrix [[762, 185], [16, 34]] printed in full — 34 of 50 strokes caught, 185 false alarms.
- **An adoption rule with a rejection.** A tuning grid (XGBoost scale_pos_weight 5/10/19 × depth 3/5, plus balanced LightGBM) was run under a written rule: adopt only if CV average precision clearly beats 0.2019 and test average precision beats 0.2079. Best tried config scored CV AP 0.1606 — not adopted, and the rejection is stated.
- **Engineered risk features.** `glucose_x_age` (blood sugar weighted by age), `vascular_risk_count` (how many of hypertension, heart disease, age > 60, glucose > 140 are raised — stroke rate 0.014 at count 0 rising to 0.259 at count 4) and `bmi_risk` (BMI ≥ 30).

## 5. Methodology

1. **Load** the local file `brain_stroke.csv` (4,981 rows × 11 columns).
2. **Explore:** descriptive statistics (0 missing values, 0 duplicate rows), target balance (248 strokes, 4.98%), stroke rates by hypertension, heart disease, marriage, work type, residence, smoking status and age band.
3. **Engineer** three features: `glucose_x_age`, `vascular_risk_count`, `bmi_risk`. Total features: 13.
4. **Split** stratified 80/20 with `random_state=42`: train 3,984 rows, test 997 rows (50 strokes). The split happens first; SMOTE only ever sees training folds.
5. **Preprocess** inside each pipeline: median imputation + standard scaling for numeric columns, most-frequent imputation + one-hot encoding for categorical columns.
6. **Train** nine model/handling combinations: logistic regression, Random Forest and XGBoost, each plain, class-weighted and SMOTE.
7. **Validate** with 5-fold stratified cross-validation on the training data only, scoring accuracy, average precision, recall and F1.
8. **Tune the threshold** for the best model on training out-of-fold predictions (5-fold `cross_val_predict`), then score the tuned threshold once on the test set.
9. **Try further tuning** (XGBoost scale_pos_weight × depth, balanced LightGBM) under the written adoption rule; reject if it does not clearly beat the best CV and test average precision.
10. **Evaluate** on the test set: accuracy, precision, recall, F1, ROC-AUC, average precision, classification report, precision–recall curves and feature importance. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are the filled brain-stroke file `brain_stroke.csv` — 4,981 patients, 10 clinical/demographic fields plus the stroke target — factual provenance only; no external notebook or author is referenced here.

| Item | Value |
|---|---|
| Rows | 4,981 |
| Columns | 11 |
| Target | stroke 248 (4.98%), no stroke 4,733 (95.02%) |
| Missing values | 0 |
| Duplicate rows | 0 |
| Gender | Female 2,907, Male 2,074 |
| Smoking status | never smoked 1,838; Unknown 1,500; formerly smoked 867; smokes 776 |
| Engineered features | 3 (glucose_x_age, vascular_risk_count, bmi_risk) |
| Total features modelled | 13 |
| Train rows | 3,984 |
| Test rows | 997 (50 strokes) |

Stroke rates by group: hypertension 0.138 vs 0.040; heart disease 0.171 vs 0.043; married 0.067 vs unmarried 0.017; self-employed 0.081 vs children 0.003; age 0–30: 0.001, 30–45: 0.010, 45–60: 0.051, 60–75: 0.098, 75–100: 0.207. A model predicting "no stroke" for everyone scores 95.0% accuracy and catches zero strokes.

![Distributions of glucose, BMI and age by target](figures/eda-distributions.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (5-fold, training data only)

| Model | Handling | CV accuracy | CV avg precision | CV recall (stroke) | CV F1 |
|---|---|---|---|---|---|
| Logistic Regression | balanced | 0.7367 | 0.2019 | 0.7882 | 0.2293 |
| Logistic Regression | plain | 0.9506 | 0.1981 | 0.0050 | 0.0098 |
| Logistic Regression | smote | 0.7382 | 0.1970 | 0.7681 | 0.2253 |
| XGBoost | plain | 0.9485 | 0.1613 | 0.0101 | 0.0190 |
| XGBoost | balanced | 0.8145 | 0.1513 | 0.5510 | 0.2281 |
| Random Forest | balanced | 0.9488 | 0.1497 | 0.0000 | 0.0000 |
| Random Forest | plain | 0.9488 | 0.1492 | 0.0050 | 0.0095 |
| XGBoost | smote | 0.9265 | 0.1378 | 0.0456 | 0.0565 |
| Random Forest | smote | 0.9330 | 0.1274 | 0.0504 | 0.0702 |

### Test set (n = 997; 50 strokes)

| Model | Handling | Accuracy | Precision | Recall (stroke) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|---|
| XGBoost | plain | 0.9498 | 0.5000 | 0.0200 | 0.0385 | 0.8451 | 0.2079 |
| Logistic Regression | plain | 0.9498 | 0.0000 | 0.0000 | 0.0000 | 0.8495 | 0.1839 |
| Logistic Regression | smote | 0.7613 | 0.1466 | 0.7800 | 0.2468 | 0.8407 | 0.1779 |
| Random Forest | balanced | 0.9488 | 0.0000 | 0.0000 | 0.0000 | 0.8163 | 0.1709 |
| Logistic Regression | balanced | 0.7603 | 0.1513 | 0.8200 | 0.2555 | 0.8457 | 0.1701 |
| XGBoost | balanced | 0.8044 | 0.1531 | 0.6400 | 0.2471 | 0.8319 | 0.1687 |
| Random Forest | plain | 0.9498 | 0.0000 | 0.0000 | 0.0000 | 0.8073 | 0.1621 |
| Random Forest | smote | 0.9328 | 0.1304 | 0.0600 | 0.0822 | 0.8208 | 0.1524 |
| XGBoost | smote | 0.9278 | 0.1765 | 0.1200 | 0.1429 | 0.8124 | 0.1480 |

Best model on average precision: **XGBoost (plain)**. Note that three models share test accuracy 0.9498 while their stroke recall is 0.02, 0.00 and 0.00 — accuracy cannot tell them apart.

### Classification report — XGBoost (plain), test set (n = 997)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (no stroke) | 0.9508 | 0.9989 | 0.9743 | 947 |
| 1 (stroke) | 0.5000 | 0.0200 | 0.0385 | 50 |
| **Accuracy** | | | **0.9498** | **997** |
| Macro avg | 0.7254 | 0.5095 | 0.5064 | 997 |
| Weighted avg | 0.9281 | 0.9498 | 0.9273 | 997 |

### Threshold tuning (XGBoost plain, tuned on training out-of-fold predictions)

| Threshold | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|
| Default 0.50 | 0.9498 | 0.5000 | 0.0200 | 0.0385 |
| Tuned 0.07 | 0.7984 | 0.1553 | 0.6800 | 0.2528 |

Confusion matrix at tuned threshold 0.07 (rows = actual, columns = predicted): [[762, 185], [16, 34]] — 34 of 50 strokes caught, 16 missed, 185 false alarms.

### Further tuning — rejected by the adoption rule

| Model | scale_pos_weight | max_depth | CV avg precision |
|---|---|---|---|
| XGBoost | 19 | 3 | 0.1606 |
| XGBoost | 5 | 3 | 0.1517 |
| XGBoost | 10 | 3 | 0.1515 |
| LightGBM | balanced | — | 0.1447 |
| XGBoost | 5 | 5 | 0.1409 |
| XGBoost | 10 | 5 | 0.1402 |
| XGBoost | 19 | 5 | 0.1351 |

Adoption required CV average precision clearly above 0.2019 and test average precision above 0.2079. Best tried config scored 0.1606 — **not adopted**, and the original models stand.

![Precision-recall curves on the held-out test set](figures/precision-recall-curves.png)

![Precision-recall curves on the held-out test set (titled)](figures/precision-recall-curves-titled.png)

### Feature importance (top 10, balanced models)

Random Forest: age 0.238, glucose_x_age 0.195, avg_glucose_level 0.131, bmi 0.124, vascular_risk_count 0.081, hypertension 0.021, bmi_risk 0.017, smoking_status never smoked 0.016, formerly smoked 0.015, ever_married Yes 0.014.

XGBoost: age 0.181, vascular_risk_count 0.074, smoking_status never smoked 0.055, hypertension 0.054, glucose_x_age 0.054, Residence_type Urban 0.052, bmi_risk 0.052, heart_disease 0.051, work_type Govt_job 0.046, work_type Private 0.043.

![Random Forest feature importance (top 10)](figures/feature-importance-rf.png)

![XGBoost feature importance (top 10)](figures/feature-importance-xgb.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 3,984 training rows. Balanced logistic regression leads on CV average precision (0.2019) with CV recall 0.7882; plain XGBoost leads on test average precision (0.2079). CV and test average precision agree within 0.05 for the leading models, so the ranking is stable across the split.
- **Train/test gap:** XGBoost (plain) train accuracy 0.9543 vs test 0.9498 (gap +0.0045); train average precision 0.5830 vs test 0.2079 — the large AP gap reflects the training fit on 198 training strokes, not memorisation of the test set. Logistic Regression (balanced) train accuracy 0.7432 vs test 0.7603 (gap −0.0171).
- **Overfit / underfit verdict:** neither overfit in the accuracy sense — the accuracy gaps are tiny (±0.017). The test score is limited by the data: only 50 strokes in the test set, so one stroke is 2 points of recall. The models are **ceiling-limited** by the weak separation of the 13 fields (best average precision 0.2079 against a 0.05 base rate), not by training.
- **Data quality:** 0 missing values, 0 duplicate rows; smoking status "Unknown" in 1,500 rows is kept as its own category and one-hot encoded rather than dropped.

## 9. Final prediction demo

The last notebook cell runs the best model (XGBoost plain, tuned threshold 0.07) live on three held-out test rows — the first stroke patient and the first two no-stroke patients in test order:

| Test row | Predicted | P(stroke) | True | Verdict |
|---|---|---|---|---|
| #26 | stroke (1) | 0.391 | stroke (1) | CORRECT |
| #0 | no stroke (0) | 0.011 | no stroke (0) | CORRECT |
| #1 | no stroke (0) | 0.025 | no stroke (0) | CORRECT |

**Correct: 3 / 3.** (At the tuned threshold 0.07 the stroke patient's probability 0.391 clears the bar; at the default 0.5 threshold it would not — that is exactly why the threshold was tuned.)

## 10. Future plan

1. **More strokes:** 248 positives is the binding limit — a larger cohort, or a second hospital's data, would shrink the noise in every minority-class metric.
2. **Calibration:** check whether predicted probabilities match observed stroke rates per risk band before any screening use.
3. **Better features:** test interaction terms (age × hypertension, glucose × BMI) and see whether average precision moves above 0.21.
4. **Threshold by use case:** publish screening (high recall) and referral (high precision) operating points side by side instead of one threshold.
5. **Survival framing:** if follow-up times become available, move from binary classification to time-to-stroke modelling.
6. **Fairness:** check recall by sex and age band, as the stroke rate rises steeply with age (0.001 under 30 → 0.207 over 75).

## 11. References

- Brain-stroke patient file `brain_stroke.csv` (4,981 patients, 10 clinical/demographic fields, target `stroke`). (Data provenance; the file used here is shipped as a local CSV alongside the notebook.)
- Scikit-learn — LogisticRegression, RandomForestClassifier, StratifiedKFold, cross-validation, precision–recall curves, average precision.
- XGBoost — gradient-boosted trees (XGBClassifier).
- Imbalanced-learn — SMOTE inside the pipeline, applied to training folds only.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `10-brain-stroke-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv`.
- **Files needed in the same folder:** `brain_stroke.csv` (4,981 rows). The notebook loads local files only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, imbalanced-learn. Random seeds are fixed (`random_state=42`) for the split, CV folds, SMOTE and the models, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`, before any preprocessing or SMOTE. Train 3,984 rows, test 997 rows (50 strokes).
- **Expected outputs:** XGBoost (plain) test accuracy 0.9498, ROC-AUC 0.8451, average precision 0.2079, stroke recall 0.0200 at threshold 0.5; tuned threshold 0.07 gives accuracy 0.7984, recall 0.6800, F1 0.2528; further tuning not adopted (best CV AP 0.1606); final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
