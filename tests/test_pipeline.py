"""Pipeline smoke tests (run from the project root: pytest tests/)."""

import joblib
import pandas as pd
import pytest

from src.config import FEATURE_ENGINEERED_PATH, PROCESSED_DATA_PATH
from src.data_preprocessing import preprocess
from src.feature_engineering import engineer_features
from src.model_training import encode_features


@pytest.fixture(scope="module")
def clean_df():
    raw = pd.read_csv(PROCESSED_DATA_PATH)
    return raw


def test_clean_data_shape(clean_df):
    assert len(clean_df) == 7043
    assert "customerID" not in clean_df.columns


def test_target_encoded(clean_df):
    assert set(clean_df["Churn"].unique()).issubset({0, 1})


def test_total_charges_numeric(clean_df):
    assert pd.api.types.is_numeric_dtype(clean_df["TotalCharges"])
    assert clean_df["TotalCharges"].notna().all()


def test_no_missing_values(clean_df):
    assert clean_df.isna().sum().sum() == 0


def test_engineered_columns_present():
    feat = pd.read_csv(FEATURE_ENGINEERED_PATH)
    for col in [
        "tenure_bucket",
        "is_new_customer",
        "tenure_log",
        "num_services",
        "num_unpaid_services",
        "contract_is_monthly",
        "autopay",
    ]:
        assert col in feat.columns


def test_preprocess_roundtrip():
    raw = pd.read_csv(PROCESSED_DATA_PATH)
    re_processed = preprocess(raw.drop(columns=["Churn"]))
    assert "Churn" not in re_processed.columns
    assert not re_processed.isna().sum().sum()


def test_encode_features_reproducible():
    engineered = pd.read_csv(FEATURE_ENGINEERED_PATH)
    X, _ = encode_features(engineered), None
    assert not X.select_dtypes(include=["object"]).columns.size


def test_artifact_columns_match_encode():
    engineered = pd.read_csv(FEATURE_ENGINEERED_PATH)
    X_train = encode_features(engineered)
    bundle = joblib.load("models/model.joblib")
    assert list(X_train.columns) == bundle["feature_columns"]


def test_predict_outputs_scores():
    from src.predict import predict_from_features, raw_records_to_features

    engineered = pd.read_csv(FEATURE_ENGINEERED_PATH).head(5)
    raw = engineered.drop(columns=["Churn"])
    features = raw_records_to_features(raw)
    scores = predict_from_features(features)
    assert len(scores) == 5
    assert scores["churn_probability"].between(0, 1).all()
    assert scores["prediction"].isin([0, 1]).all()
