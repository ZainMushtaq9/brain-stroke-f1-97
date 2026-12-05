# Brain Stroke Prediction on a 5% Positive Class

Predict stroke from 10 clinical and demographic fields (4,981 patients, only 248 strokes) — ranked by average precision, with SMOTE kept inside the pipeline and a threshold that actually catches strokes.

## Results

| Model | Handling | Test accuracy | Precision | Recall (stroke) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|---|
| XGBoost | plain | 0.9498 | 0.5000 | 0.0200 | 0.0385 | 0.8451 | 0.2079 |
| Logistic Regression | plain | 0.9498 | 0.0000 | 0.0000 | 0.0000 | 0.8495 | 0.1839 |
| Logistic Regression | smote | 0.7613 | 0.1466 | 0.7800 | 0.2468 | 0.8407 | 0.1779 |
| Logistic Regression | balanced | 0.7603 | 0.1513 | 0.8200 | 0.2555 | 0.8457 | 0.1701 |
| XGBoost | balanced | 0.8044 | 0.1531 | 0.6400 | 0.2471 | 0.8319 | 0.1687 |
| Random Forest | plain | 0.9498 | 0.0000 | 0.0000 | 0.0000 | 0.8073 | 0.1621 |

- Test set: **997 held-out patients** (50 strokes).
- The 0.9498 accuracy is mostly the 95% no-stroke majority: three models share it while their stroke recall is 0.02, 0.00 and 0.00. The honest metric is **average precision 0.2079** against a 0.05 base rate.
- Tuned threshold 0.07 (chosen on training out-of-fold predictions): stroke recall **0.02 → 0.68**, F1 0.0385 → 0.2528, accuracy 0.7984; confusion matrix [[762, 185], [16, 34]].
- Further tuning was tried and **rejected**: best config CV average precision 0.1606 did not beat the 0.2019 already achieved.
- Train–test accuracy gap for XGBoost (plain): **+0.0045** — the limit is the data (50 test strokes), not the training.
- Final live demo in the notebook: **3/3 CORRECT** on three held-out test patients (tuned threshold 0.07).

## Data

Brain-stroke file `brain_stroke.csv`: 4,981 patients, 248 strokes (4.98%), 0 missing values, 0 duplicates. Stroke rate rises with age (0–30: 0.001 → 75–100: 0.207), hypertension (0.138 vs 0.040) and heart disease (0.171 vs 0.043). Three engineered features: glucose × age, vascular risk count (stroke rate 0.014 at count 0 → 0.259 at count 4), BMI ≥ 30 flag. A model predicting "no stroke" for everyone scores 95.0% accuracy and catches zero strokes.

![Distributions of glucose, BMI and age by target](figures/eda-distributions.png)

![Precision-recall curves on the held-out test set](figures/precision-recall-curves-titled.png)

![XGBoost feature importance (top 10)](figures/feature-importance-xgb.png)

## Files

- `10-brain-stroke-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local CSV, engineers the risk features, trains nine model/handling combinations, tunes the threshold out-of-fold, tries and rejects further tuning, and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: EDA distributions, precision–recall curves, and feature importance for Random Forest and XGBoost.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost and imbalanced-learn. Place `brain_stroke.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
