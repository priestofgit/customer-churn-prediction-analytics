"""Prediction service: model loading, single/batch predict, logging, export."""

import csv
import logging
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH, PREDICTION_LOG_PATH, THRESHOLD_PATH
from src.data_preprocessing import preprocess
from src.feature_engineering import engineer_features
from src.model_training import encode_features

logger = logging.getLogger(__name__)

_artifacts = {}


def load_artifacts(force: bool = False) -> dict:
    """Load (and cache) the persisted model + metadata."""
    if not force and _artifacts:
        return _artifacts

    bundle = joblib.load(MODEL_PATH)
    threshold = joblib.load(THRESHOLD_PATH)
    artifacts = {
        "model": bundle["model"],
        "feature_columns": bundle["feature_columns"],
        "model_name": bundle.get("name", "unknown"),
        "threshold": threshold,
    }
    if force:
        return artifacts
    _artifacts.update(artifacts)
    return _artifacts


def predict_probabilities(X: pd.DataFrame) -> np.ndarray:
    """Return churn probabilities (0-1) for a model-ready frame."""
    artifacts = load_artifacts()
    cols = artifacts["feature_columns"]
    X_aligned = X.reindex(columns=cols, fill_value=0)
    return artifacts["model"].predict_proba(X_aligned)[:, 1]


def predict_from_features(X: pd.DataFrame) -> pd.DataFrame:
    """Score a model-ready feature frame; returns proba + class per row."""
    artifacts = load_artifacts()
    proba = predict_probabilities(X)
    return pd.DataFrame(
        {
            "churn_probability": proba.round(4),
            "prediction": (proba >= artifacts["threshold"]).astype(int),
        }
    )


def raw_records_to_features(records: pd.DataFrame) -> pd.DataFrame:
    """Convert raw customer records into the model-ready feature frame.

    Runs the identical preprocessing + feature-engineering + encoding steps
    used during training, then aligns columns to the persisted feature order.
    """
    artifacts = load_artifacts()
    clean = preprocess(records)
    engineered = engineer_features(clean)
    return encode_features(engineered, known_columns=artifacts["feature_columns"])


def ensure_log_file() -> None:
    PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not PREDICTION_LOG_PATH.exists():
        PREDICTION_LOG_PATH.write_text(
            "timestamp,customer_id,churn_probability,prediction,features\n",
            encoding="utf-8",
        )


def log_predictions(df: pd.DataFrame) -> None:
    """Append scored rows to the prediction log."""
    if df.empty:
        return
    ensure_log_file()
    df = df.copy()
    df["timestamp"] = datetime.now().isoformat(timespec="seconds")
    if "customer_id" not in df.columns:
        df["customer_id"] = df.index.map(str)
    df["features"] = df.get("features", pd.Series("", index=df.index))
    cols = ["timestamp", "customer_id", "churn_probability", "prediction", "features"]
    df[cols].to_csv(PREDICTION_LOG_PATH, mode="a", header=False, index=False)
    logger.info("Logged %d predictions to %s", len(df), PREDICTION_LOG_PATH)


def export_results(df: pd.DataFrame) -> bytes:
    """Return scored results as CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def read_prediction_log(n: int = 50) -> pd.DataFrame:
    """Read the last ``n`` logged predictions."""
    if not Path(PREDICTION_LOG_PATH).exists():
        return pd.DataFrame()
    return pd.read_csv(PREDICTION_LOG_PATH).tail(n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    artifacts = load_artifacts(force=True)
    print("Loaded model:", artifacts["model_name"], "| threshold:", artifacts["threshold"])
