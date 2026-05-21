# Early Detection of Alzheimer's Disease — ML Pipeline

A complete machine-learning pipeline that predicts Alzheimer's disease risk
from clinical, demographic, and lifestyle data. Compares a Logistic Regression
baseline against Decision Tree variants (default and GridSearchCV-tuned),
with auxiliary Genetic Algorithm feature selection and an SVM cross-algorithm
check.

## Headline results

Final model — Decision Tree, depth 5, minimum 10 samples per leaf, tuned via
GridSearchCV with 5-fold stratified cross-validation:

| Metric            | Score              |
| ----------------- | ------------------ |
| Accuracy          | 95.1%              |
| Precision         | 94.6%              |
| Recall            | 91.4%              |
| F1                | 93.0%              |
| ROC AUC           | 0.949              |
| 5-fold CV F1      | 0.885 ± 0.018      |

The model catches 139 of 152 Alzheimer cases in the held-out test set
(13 false negatives).

## Model progression

The work isn't built around the final number — it's built around the gain
between models, each gain explained methodologically:

- **Model 1 — Logistic Regression (baseline)**: F1 = 74.0%. Linear-additive
  reference point.
- **Model 2 — Decision Tree (default parameters)**: F1 = 81.9% (+7.9). Captures
  non-linear feature interactions a linear classifier cannot.
- **Model 3 — Decision Tree (optimised)**: F1 = 93.0% (+11.1). Constraining
  depth from 18 to 5 and requiring at least 10 samples per leaf eliminates
  the overfitting visible in Model 2. This is the largest single gain in
  the pipeline.

The cross-validation F1 of 0.885 ± 0.018 across five folds confirms the
optimised model is stable, not a single-split lucky draw.

## What's in the notebook

84 cells total — 46 code, 38 markdown explaining each decision.

- **Data engineering**: cleaning, SMOTE balancing, feature scaling, train/test split
- **EDA**: feature distributions, correlation analysis, VIF multicollinearity
  check, k-means clustering with a feature-weighted variant
- **Statistical significance testing** on the EDA findings
- **Three primary models** plus Genetic Algorithm feature selection and an
  SVM cross-algorithm comparison
- **Evaluation**: confusion matrices, ROC and Precision-Recall curves,
  feature importance comparison between LR coefficients and DT Gini,
  threshold analysis, misclassification analysis
- **Capability scenarios**: stress-tests on synthetic patient profiles
  representing high-risk, low-risk, and ambiguous clinical presentations

The strongest predictors across both LR coefficients and DT Gini importance
are the cognitive and functional features (`FunctionalAssessment`, `MMSE`,
`ADL`, `MemoryComplaints`). Demographic and lifestyle features
(`Age`, `BMI`, `Smoking`, etc.) contribute marginally.

## Dataset

Synthetic Alzheimer's Disease Dataset — 2150 patient records, 34 features
covering demographics, lifestyle (BMI, smoking, sleep, diet, exercise),
cardiovascular indicators (systolic/diastolic BP, cholesterol panel),
cognitive measures (MMSE, ADL, functional assessment), and clinical
symptoms. The dataset is synthetic — no real patient data — so there are
no privacy concerns redistributing it here.

## Files

```
alzheimer-detection.ipynb   Main notebook (84 cells, fully annotated)
alzheimer_dataset.csv       Dataset (2150 rows × 34 columns)
requirements.txt            Python dependencies
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook alzheimer-detection.ipynb
```

The notebook expects `alzheimer_dataset.csv` to be in the same directory.

## License

MIT — see `LICENSE`.
