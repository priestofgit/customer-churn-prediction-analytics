# Customer Churn Prediction Web App — Complete Project Spec

Built an end-to-end machine learning application to identify customers at risk of churning, combining predictive modeling with an interactive dashboard for business decision-making.

---

## 1. What This Project Does

- Predicts whether a telecom customer will churn (Yes/No)
- Shows the churn **probability** for each customer
- Explains **why** a customer is at risk (feature importance)
- Lets analysts explore data, run batch analysis on CSV uploads, and export results

---

## 2. Tech Stack & Dependencies

**ML & Data**
- `pandas`, `numpy`
- `scikit-learn` (models, pipeline, metrics, preprocessing, feature importance)
- `xgboost`
- `joblib` (model + scaler persistence)

**Web App**
- `streamlit` (>= 1.30)
- `plotly` (interactive charts)
- `matplotlib`, `seaborn` (EDA charts)
- `python-multipart` (batch CSV upload parsing)

**Utilities**
- `python-dotenv` (config)
- `pytest` (tests)
- `black` / `ruff` (linting/formatting)

**`requirements.txt`**

```
pandas==2.x
numpy
scikit-learn
xgboost
joblib
streamlit
plotly
matplotlib
seaborn
python-multipart
```

---

## 3. Dataset

Use the **IBM Telco Customer Churn** dataset (available on Kaggle / IBM Samples). It matches "7K+ records, 15+ attributes."

- **7,043 rows**, ~21 columns
- **Target**: `Churn` (Yes/No) → binary classification

### Feature groups (15+ attributes)

| Group | Columns |
|---|---|
| Customer / Account | `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract` |

> **Gotcha**: `TotalCharges` is stored as strings in the raw CSV → cast to numeric (and handle blanks for 0-tenure customers).

---

## 4. Project Structure

```
project/
├── data/
│   ├── raw/                 # telco_churn.csv (download here)
│   └── processed/           # cleaned dataset output
├── models/                  # saved model.joblib, scaler.joblib, features.json
├── logs/
│   └── predictions.csv      # prediction log
├── src/
│   ├── config.py            # paths, constants, feature lists
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── eda.py               # EDA report + charts
│   ├── model_training.py    # trains/compares all 4 models
│   ├── model_evaluation.py  # metrics + feature importance
│   ├── predict.py           # predict(), predict_proba(), logging, export
│   └── recommendation.py    # rule-based churn recommendations
├── app/
│   └── app.py               # Streamlit 5-tab app
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## 5. Phase 1 — Data Cleaning & Preprocessing

- Load CSV, drop `customerID` (non-predictive)
- Fix data types: `TotalCharges` → float (coerce errors), `tenure` / `MonthlyCharges` → numeric
- Handle missing values (0-tenure blank `TotalCharges` → 0 or fill)
- Standardize categoricals (strip spaces, unify `Yes`/`No`/`No internet service` → `No`)
- Encode:
  - **One-Hot** for nominal: `PaymentMethod`, `InternetService`, `Contract`, `gender`
  - **Label/Binary** for Yes/No columns
- Scale numeric features with `StandardScaler` (keep the scaler for deployment)
- Encode target: `Churn` → 1/0
- **Train/test split**: 80/20, `stratify=y`

---

## 6. Phase 2 — Feature Engineering

**Tenure-based**
- Tenure buckets: `0–6`, `7–12`, `13–24`, `25–36`, `37+` months
- `is_new_customer`
- `tenure_log`

**Service-based**
- `num_services` (count of subscribed services)
- `num_unpaid_services` (OnlineSecurity / OnlineBackup / TechSupport = "No")
- `avg_service_charges` = `MonthlyCharges / num_services`
- `contract_is_monthly`
- `has_online_security`, `has_tech_support`

**Payment / Account**
- `autopay` (electronic check vs others)
- `is_paperless`

**Optional**
- Interaction terms (e.g., `tenure × monthly_charges`)

> Save the engineered feature list to `features.json` so the app reuses the same order.

---

## 7. Phase 3 — Exploratory Data Analysis (15+ attributes)

- **Univariate**: distributions of tenure, charges; churn class balance
- **Bivariate vs churn** — key drivers:
  - `Contract`: monthly contract → high churn
  - `tenure`: short tenure → high churn
  - `MonthlyCharges`: higher → higher churn
  - `PaymentMethod`: electronic check → high churn
  - `TechSupport` / `OnlineSecurity`: "No" → high churn
  - `PaperlessBilling`, `SeniorCitizen` — moderate impact
- **Correlation heatmap** for numeric features
- **Charts**: bar plots, box plots, KDE, churn-rate by segment
- Outputs: `eda_report.md` + `charts/` folder

---

## 8. Phase 4 — Model Building & Comparison (4 models)

| Model | Key params to tune |
|---|---|
| Logistic Regression | C, max_iter, solver |
| Decision Tree | max_depth, min_samples_split, min_samples_leaf |
| Random Forest | n_estimators, max_depth, min_samples_split |
| XGBoost | n_estimators, learning_rate, max_depth, subsample |

- **Stratified K-Fold CV** (e.g., 5 folds) + optional `GridSearchCV` / `RandomizedSearchCV`
- Optional imbalance handling: `class_weight='balanced'` or SMOTE — compare the effect
- Save a per-model metric comparison table → `models/comparison.csv`

---

## 9. Phase 5 — Evaluation Metrics

- **ROC-AUC** (primary ranking metric)
- **F1-score**, **Precision**, **Recall**
- Confusion matrix + classification report
- **Threshold tuning**: optimize decision threshold from the precision-recall curve (default 0.5)
- **Feature importance**: coefficients (LR) / `feature_importances_` (RF, DT, XGB) → sorted table for the dashboard
- Select best model by **ROC-AUC + F1** tradeoff (typically XGBoost or Random Forest)

---

## 10. Phase 6 — Model Persistence

Save with `joblib`:
- `models/model.joblib` — best trained pipeline/model
- `models/scaler.joblib`
- `models/features.json` — feature order + encoder config
- `models/threshold.joblib` — optimal threshold
- `models/feature_importance.csv`

> Best practice: wrap the whole flow in a single `sklearn.Pipeline` so the app only needs `predict()` / `predict_proba()`.

---

## 11. Streamlit App — 5 Tabs

Run with `streamlit run app/app.py`

### 1. Overview
Key KPIs (total customers, churn rate, avg charges, model AUC), summary stats, and a "which customer is at risk" highlight table.

### 2. Churn Prediction
Sidebar input form for all features → churn prediction, `predict_proba` probability gauge, confidence, and **actionable recommendation**.

### 3. Feature Importance
Horizontal bar chart (Plotly) of top-N importances, grouped by feature type.

### 4. Explore / Insights
Interactive filters (contract, internet service, tenure range, charges) → dynamic churn-rate charts and driver tables.

### 5. Batch CSV Upload
`st.file_uploader` for CSV → validate columns → batch predict → show scored table → `st.download_button` to export results.

Shared helpers: `load_model()`, cached feature lists, session state for uploads.

---

## 12. Prediction Logging

- Every single/batch prediction appended to `logs/predictions.csv`:
  `timestamp`, `customer_id`, probability, prediction, features
- Show "last N predictions" table on the Overview / Prediction tab

---

## 13. CSV Export

- Scored batch results: original features + `churn_probability` + `prediction` + `recommendation` → `st.download_button`
- Export the prediction log as CSV too

---

## 14. Recommendations Logic

Rule-based mapping of high-risk indicators → actions:

| Risk indicator | Action |
|---|---|
| Monthly contract | Suggest switching to a 1–2 year contract |
| No TechSupport / OnlineSecurity | Upsell support bundle |
| High MonthlyCharges + low tenure | Offer discount / loyalty program |
| Electronic check payment | Promote autopay with bill credit |
| Multiple churn flags | Assign retention specialist (priority) |

---

## 15. Running & Verification

1. `pip install -r requirements.txt`
2. Download the dataset → `data/raw/telco_churn.csv`
3. `python src/model_training.py` → produces models + comparison table
4. `streamlit run app/app.py`
5. Optional: `pytest tests/` to validate the pipeline

---

## 16. Deployment Options (Bonus)

- **Streamlit Community Cloud** — connect the GitHub repo, done
- **Dockerfile** — streamlit image + copy the models folder
- **Real-time API** — expose predictions via FastAPI; keep Streamlit as the dashboard

---

## 17. Suggested Resume Bullet Points

- Built the complete ML pipeline in Python (Pandas, NumPy, scikit-learn): cleaned and preprocessed 7K+ customer records, engineered tenure- and service-based features, and ran exploratory analysis across 15+ attributes to surface key churn drivers (contract type, monthly charges, tenure, payment method).
- Trained and compared 4 classification models (Logistic Regression, Decision Tree, Random Forest, XGBoost), selecting the best performer based on ROC-AUC, F1-score, Precision, and Recall.
- Developed a 5-tab Streamlit application with churn prediction, probability scoring, feature importance visualization, interactive filters, and batch CSV upload for real-time customer risk analysis.
- Added model persistence, prediction logging, and CSV export, enabling reusable predictions and supporting customer retention planning with actionable recommendations.
