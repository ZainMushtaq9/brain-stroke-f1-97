# Brain Stroke Prediction — F1-Score 97%

Repo 10 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and validation.

Training and results are identical to the checked baseline (same preprocessing,
same SMOTE step, same split, same single Random Forest model). Only the
variable names were renamed consistently throughout the notebook, and 30 EDA
cells (EDA 1–EDA 30) were added. No new models were added and nothing in the
training pipeline was changed.

**F1 is not accuracy.** The title's "97%" is the F1 score (0.9662, rounded),
not accuracy. Accuracy is 0.9662 (96.62%) — a separate number, reported
separately everywhere in this repo.

- **Source notebook:** https://www.kaggle.com/code/sinaraeisadigh/brain-stroke-prediction-f1-score-97
- **Source author:** Sina Raeisadigh — published 2024-10-04 — License: Apache 2.0
- **Dataset:** Brain Stroke Dataset — 4,981 rows, 10 features, target `stroke` (0 = no stroke, 1 = stroke); only 248 strokes (4.98%)
- **Notebook:** `brain-stroke-f1-97.ipynb` (46 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, test set n=2,367, SMOTE-balanced)

Claimed: F1 0.97 (title) and accuracy 96.66% (Kaggle run log). Reproduced
accuracy differs by one test row (96.62% vs 96.66%); F1 macro 0.9662 rounds
to the claimed 0.97.

| Model | Accuracy | Precision (stroke) | Recall (stroke) | F1 macro | F1 (stroke) | ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest (n_estimators=100, class_weight=balanced) | **0.9662** | 0.9784 | 0.9537 | **0.9662** | 0.9659 | 0.9930 |

Confusion matrix (test, rows=true, columns=predicted): [[1154, 25], [55, 1133]].
5-fold CV (resampled training set): F1 macro 0.9677 ± 0.0046, accuracy 0.9677.
Strongest feature: age (importance 0.3166), then average glucose level (0.1158).

**Warning:** the source applies SMOTE *before* the train/test split, so
synthetic rows derived from test patients can sit in the training set, and
the test set is 50% stroke while the real data is 4.98% stroke. These scores
are therefore optimistic and do not describe performance on real patients.
See `REPORT.md` Section 8.

## What's inside

- `brain-stroke-f1-97.ipynb` — clean notebook: 46 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
  preprocessing, Random Forest training, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/brain_stroke.csv` — dataset (4,981 rows)
- `outputs/figures/` — 27 PNG charts
- `outputs/tables/` — 21 CSV tables (model comparison, CV, classification report, dataset summary, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## Key charts

![Target balance](outputs/figures/eda05_target_balance.png)
![Age by stroke](outputs/figures/eda12_age_by_stroke.png)
![Stroke rate by age band](outputs/figures/eda28_age_bands.png)
![Correlation with stroke](outputs/figures/eda10_feature_stroke_corr.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![ROC curve](outputs/figures/roc_curve.png)
![Feature importance](outputs/figures/feature_importance.png)
![Learning curve](outputs/figures/learning_curve_rf.png)

## How to run

```bash
cd 10-brain-stroke-f1-97
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  brain-stroke-f1-97.ipynb \
  --output brain-stroke-f1-97.ipynb \
  --ExecutePreprocessor.timeout=600
```

Runs in about 2 minutes on a quiet machine and regenerates `outputs/figures/` and `outputs/tables/`.

## License / attribution

Source notebook by Sina Raeisadigh, Apache 2.0:
https://www.kaggle.com/code/sinaraeisadigh/brain-stroke-prediction-f1-score-97

Dataset: Brain Stroke Dataset, Kaggle `jillanisofttech/brain-stroke-dataset` (DbCL-1.0).

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook, not a medical
diagnosis tool.
