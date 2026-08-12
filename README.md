# Customer Churn Prediction Web App

End-to-end ML application that predicts whether telecom customers will churn, explains the drivers, and supports batch risk analysis through an interactive Streamlit dashboard.

## Features

- **Complete ML pipeline** in Python (Pandas, NumPy, scikit-learn): cleaning, preprocessing, feature engineering, EDA across 15+ attributes
- **4 classification models compared**: Logistic Regression, Decision Tree, Random Forest, XGBoost (ranked by ROC-AUC with stratified 5-fold CV)
- **5-tab Streamlit app**: Overview KPIs, single-customer churn prediction with probability gauge, feature importance, interactive exploration, and batch CSV upload
- **Model persistence** (`joblib`), **prediction logging**, **CSV export**, and rule-based retention recommendations

## Project Structure

```
project/
├── data/
│   ├── raw/                    # WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/              # cleaned + engineered datasets
├── models/                     # model.joblib, scaler, features, importance, metrics
├── logs/predictions.csv        # prediction log
├── reports/                    # EDA report + charts
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── eda.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── predict.py
│   └── recommendation.py
├── app/app.py                  # Streamlit dashboard
├── tests/test_pipeline.py
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Download the **IBM Telco Customer Churn** dataset to `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows, 21 columns).

## Run the pipeline

```bash
python -m src.data_preprocessing     # clean -> data/processed/telco_clean.csv
python -m src.feature_engineering    # engineer -> data/processed/telco_features.csv
python -m src.eda                    # EDA report + charts -> reports/
python -m src.model_training         # train/compare 4 models -> models/
python -m src.model_evaluation       # test metrics, threshold, importance -> models/
```

## Run the web app

```bash
streamlit run app/app.py
```

### The 5 tabs

1. **Overview** — KPIs, model comparison, most-at-risk customers, recent predictions
2. **Churn Prediction** — input customer attributes, get churn probability + recommendation
3. **Feature Importance** — top-N influential features (Plotly)
4. **Explore** — filter and inspect churn drivers (contract, tenure, payment, internet)
5. **Batch Upload** — upload a CSV, score all customers, download results

## Tests

```bash
pytest tests/
```

## Results

Best model (on this dataset): **Logistic Regression** — test ROC-AUC ~0.85, F1 ~0.65 (threshold tuned for F1). Key churn drivers: contract type, tenure, monthly charges, payment method, internet service.

## Deployment (optional)

- Streamlit Community Cloud: push the repo to GitHub and deploy
- Docker: build a `streamlit` image and copy the `models/` directory
- Real-time API: expose `src/predict.py` behind FastAPI, keep Streamlit as the dashboard
