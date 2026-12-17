# RetailMind AI

## Product vision
RetailMind AI is a single retail AI platform built incrementally over 35 days.
Each day adds one module to the same repository. Phase 1 builds a **customer churn
prediction service**: given a customer's profile, it returns whether they are likely
to leave and the probability, so retention teams can act before the customer churns.

## Repo layout
```
RetailMind_AI/
├── data/
│   ├── churn/     # Telco-Customer-Churn.csv (Kaggle) goes here
│   └── vision/    # Phase 2 image dataset
├── src/
│   ├── churn/     # churn_utils.py, features.py, predict.py
│   └── vision/    # Phase 2 vision modules
├── models/
│   ├── churn/     # saved pipelines (.joblib) and the ANN (.keras)
│   └── vision/    # Phase 2 saved models
├── notebooks/
│   ├── churn/     # one notebook per day
│   └── vision/    # Phase 2 notebooks
├── reports/
│   └── churn/     # CSV / PNG outputs from the notebooks
├── docs/
│   └── assets/
└── README.md
```

## Setup
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```
Download the Telco Customer Churn CSV from Kaggle into `data/churn/`, then run the notebooks in `notebooks/churn/` in order (Day 1 → Day 5).
Each notebook writes its results into this README automatically.

## Using the prediction service
```python
import pandas as pd
from src.churn.predict import predict

rows = pd.read_csv("data/churn/Telco-Customer-Churn.csv").head(3)
print(predict(rows))   # predicted_churn, churn_probability
```
`predict()` loads `models/churn/churn_production.joblib` (Day 4) if it exists, otherwise the Day 1 baseline. It never retrains.

---

## Day 1 — Baseline churn pipeline
Pipeline: train/test split (80/20, stratified, `random_state=42`) → ColumnTransformer
(median impute + StandardScaler for numerics, most-frequent impute + OneHotEncoder for categoricals)
→ LogisticRegression (`class_weight="balanced"`). Saved as `models/churn/churn_day1_baseline.joblib`.

<!-- DAY1:START -->
**Data:** 7043 rows × 21 columns. Churn balance — No: 5174 (73.5%), Yes: 1869 (26.5%).
Missing values: 11 blank `TotalCharges` values (median-imputed inside the pipeline).

**Baseline metrics (hold-out test set):**

| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |
|---|---|---|---|---|---|
| Day 1 — Logistic Regression baseline | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8413 |
<!-- DAY1:END -->

## Day 2 — Decision Tree vs Random Forest vs SVM
Same preprocessing and split as Day 1. Main metric: **recall for the churn class**.
The champion is chosen by mean 3-fold cross-validation recall on the training set
(not test recall, so the hold-out set stays unbiased). Saved as `models/churn/churn_day2_champion.joblib`.

<!-- DAY2:START -->
| Model | Accuracy | Precision | Recall | ROC_AUC | CV_Recall |
|---|---|---|---|---|---|
| SVM | 0.7438 | 0.5115 | 0.7727 | 0.8211 | 0.7793 |
| Random Forest | 0.7672 | 0.5542 | 0.6283 | 0.8224 | 0.6321 |
| Decision Tree | 0.7317 | 0.4946 | 0.4866 | 0.6537 | 0.4910 |

**Winner: SVM** — it had the highest mean cross-validation recall on the training data
(0.7793), and on the hold-out set it reached recall 0.7727
with ROC-AUC 0.8211. Recall is the priority because missing a customer who is about
to churn costs more than contacting one who would have stayed.
<!-- DAY2:END -->

## Day 3 — Tuning + bias-variance
GridSearchCV (3-fold stratified CV, `scoring="recall"`) for each candidate. Saved as `models/churn/churn_v3.joblib`.

<!-- DAY3:START -->
**GridSearchCV results (3-fold CV recall on training data):**

| Model | Best_Parameters | Train_Recall | CV_Recall | CV_Recall_Std | Diagnosis |
|---|---|---|---|---|---|
| SVM | {'model__C': 0.5, 'model__gamma': 'auto'} | 0.8281 | 0.8194 | 0.0045 | Good balance: small gap and acceptable validation score |
| Decision Tree | {'model__max_depth': 4, 'model__min_samples_leaf': 1} | 0.8023 | 0.7953 | 0.0200 | Good balance: small gap and acceptable validation score |
| Random Forest | {'model__max_depth': 10, 'model__min_samples_leaf': 3, 'model__n_estimators': 250} | 0.9234 | 0.7766 | 0.0048 | High variance (overfitting): large train/validation gap |

**Champion:** SVM, best hyperparameters `{'model__C': 0.5, 'model__gamma': 'auto'}`,
CV recall 0.8194.

**Hold-out test metrics:**

| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |
|---|---|---|---|---|---|
| Day 3 — Tuned SVM | 0.6955 | 0.4579 | 0.7995 | 0.5823 | 0.8245 |

**Bias-variance diagnosis:** Good balance: small gap and acceptable validation score.
Learning curve (`reports/day3_learning_curve.png`): final train/validation gap 0.0087. Small gap and flat curves: the model is data-saturated; more informative features (Day 4) are the next lever.
<!-- DAY3:END -->

## Day 4 — Feature engineering + ensembles (Phase-1 final)
Engineered features: tenure buckets, `TotalCharges / tenure`, month-to-month contract flag,
electronic-check flag, fiber-optic flag, number of add-on services.
Production pipeline: `FunctionTransformer(add_customer_features)` → preprocessing → `SelectKBest(k=30)` → model.
Saved as `models/churn/churn_production.joblib` and used by `predict()`.

<!-- DAY4:START -->
**Does each engineered feature add value?** (Logistic Regression, 3-fold CV, change vs original columns)

| Feature | CV_Recall | CV_ROC_AUC | Recall_Change | ROC_AUC_Change |
|---|---|---|---|---|
| (original columns only) | 0.8033 | 0.8467 | 0.0000 | 0.0000 |
| tenure_group | 0.7960 | 0.8464 | -0.0074 | -0.0002 |
| average_charge_per_month | 0.8013 | 0.8466 | -0.0020 | -0.0001 |
| is_month_to_month | 0.8033 | 0.8467 | 0.0000 | -0.0000 |
| uses_electronic_check | 0.8027 | 0.8467 | -0.0007 | -0.0000 |
| has_fiber_optic | 0.8027 | 0.8467 | -0.0007 | 0.0000 |
| num_addon_services | 0.8033 | 0.8467 | 0.0000 | -0.0000 |
| (all engineered features) | 0.7953 | 0.8463 | -0.0080 | -0.0004 |

**Ensembles vs Day 3 champion:**

| Model | Accuracy | Precision | Recall | F1 | ROC_AUC | CV_Recall |
|---|---|---|---|---|---|---|
| Day 3 champion (churn_v3) | 0.6955 | 0.4579 | 0.7995 | 0.5823 | 0.8245 | 0.8194 |
| Random Forest (bagging) | 0.7630 | 0.5403 | 0.7166 | 0.6161 | 0.8214 | 0.7264 |
| XGBoost (boosting) | 0.7324 | 0.4975 | 0.7888 | 0.6101 | 0.8290 | 0.8000 |

**Production model:** XGBoost (boosting) (highest CV recall among the ensembles), saved as `models/churn/churn_production.joblib`.
Note: the Day 3 champion had a higher CV recall, but the Day 4 pipeline is promoted because it bundles feature engineering + preprocessing + model into one frozen production artefact.

### Phase-1 results (Day 1 → Day 4, same hold-out set)

| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |
|---|---|---|---|---|---|
| Day 1 — Logistic Regression baseline | 0.7402 | 0.5068 | 0.7914 | 0.6180 | 0.8366 |
| Day 2 — Champion | 0.7516 | 0.5213 | 0.7861 | 0.6269 | 0.8538 |
| Day 3 — Tuned champion (churn_v3) | 0.6955 | 0.4579 | 0.7995 | 0.5823 | 0.8245 |
| Day 4 — Production: XGBoost (boosting) | 0.7324 | 0.4975 | 0.7888 | 0.6101 | 0.8290 |
<!-- DAY4:END -->

## Day 5 — Keras ANN vs classical champion
Feed-forward network: normalised inputs → Dense(64, ReLU) → Dropout → Dense(32, ReLU) → Dropout → Dense(1, sigmoid),
binary cross-entropy, Adam, EarlyStopping on `val_loss`. Saved as `models/churn/churn_day5_ann.keras`
(+ `models/churn/churn_day5_preprocessor.joblib`).

<!-- DAY5:START -->
MNIST warm-up test accuracy: 0.9718.

**Benchmark (same hold-out set and metrics as Phase 1):**

| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |
|---|---|---|---|---|---|
| Phase-1 champion (churn_production) | 0.7324 | 0.4975 | 0.7888 | 0.6101 | 0.8290 |
| ANN shallow [16] | 0.7189 | 0.4825 | 0.8128 | 0.6056 | 0.8343 |
| ANN main [64, 32] | 0.7055 | 0.4680 | 0.8021 | 0.5911 | 0.8314 |
| ANN deeper [128, 64, 32] | 0.7033 | 0.4665 | 0.8182 | 0.5942 | 0.8308 |

**Did depth help?** Depth did not help meaningfully: the deeper network's ROC-AUC was within 0.01 of the shallow network's (or lower). This tabular data does not need many layers.

**Result:** The ANN achieved higher hold-out churn recall than the classical champion in this run.

**When to use which**
- **Classical model (Day 4 production pipeline)** — default for this tabular churn data: trains in seconds,
  easier to explain (feature importances, selected features), one joblib file, and no TensorFlow at inference.
- **ANN** — worth it when the data is much larger, has many interacting or unstructured inputs
  (text, clickstreams, images), or when it clearly beats the classical model on recall/ROC-AUC
  enough to justify the extra training cost, tuning and harder explainability.
<!-- DAY5:END -->
