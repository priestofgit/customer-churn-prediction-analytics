"""Central configuration: paths, constants and feature lists."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "telco_clean.csv"
FEATURE_ENGINEERED_PATH = PROCESSED_DIR / "telco_features.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
FEATURES_PATH = MODELS_DIR / "features.json"
THRESHOLD_PATH = MODELS_DIR / "threshold.joblib"
IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"
COMPARISON_PATH = MODELS_DIR / "comparison.csv"
METRICS_PATH = MODELS_DIR / "metrics.json"

LOGS_DIR = BASE_DIR / "logs"
PREDICTION_LOG_PATH = LOGS_DIR / "predictions.csv"

REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
EDA_REPORT_PATH = REPORTS_DIR / "eda_report.md"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "Churn"

DROP_COLUMNS = ["customerID"]

NOMINAL_COLUMNS = ["gender", "InternetService", "Contract", "PaymentMethod"]

YES_NO_COLUMNS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
]

NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

TENURE_BUCKET_BINS = [0, 6, 12, 24, 36, float("inf")]
TENURE_BUCKET_LABELS = ["0-6", "7-12", "13-24", "25-36", "37+"]

# Features engineered in feature_engineering.py (kept after training)
SERVICE_YES_NO_COLUMNS = [
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PREDICTION_LOG_COLUMNS = [
    "timestamp",
    "customer_id",
    "churn_probability",
    "prediction",
    "features",
]

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
