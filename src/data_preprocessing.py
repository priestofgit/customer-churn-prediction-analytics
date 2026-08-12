"""Data cleaning and preprocessing pipeline."""

import logging

import pandas as pd

from src.config import (
    DROP_COLUMNS,
    NUMERIC_COLUMNS,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET,
)

logger = logging.getLogger(__name__)


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Churn CSV."""
    df = pd.read_csv(path)
    logger.info("Loaded %d rows x %d cols from %s", *df.shape, path)
    return df


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to their correct types."""
    df = df.copy()
    # TotalCharges is stored as strings in the raw file; blank cells exist
    # for brand-new customers (tenure == 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    for col in ["tenure", "MonthlyCharges"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and standardize Yes/No/No internet service values."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    service_like = [
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for col in service_like:
        if col in df.columns:
            df[col] = df[col].replace({"No internet service": "No"})
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill remaining missing values."""
    df = df.copy()
    # New customers have no accumulated total charges -> fill with 0.
    zero_tenure_mask = df["tenure"] == 0
    df.loc[zero_tenure_mask & df["TotalCharges"].isna(), "TotalCharges"] = 0
    # Any other rows with a missing TotalCharges: derive from tenure * monthly.
    still_missing = df["TotalCharges"].isna()
    if still_missing.any():
        derived = df.loc[still_missing, "tenure"] * df.loc[still_missing, "MonthlyCharges"]
        df.loc[still_missing, "TotalCharges"] = derived.fillna(0)
    return df


def drop_and_encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-predictive columns and encode the target as 1/0."""
    df = df.copy()
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    if TARGET in df.columns:
        if df[TARGET].dtype == object:
            df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)
        else:
            df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).astype(int)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline on a raw DataFrame."""
    df = fix_dtypes(df)
    df = clean_categoricals(df)
    df = handle_missing(df)
    df = drop_and_encode_target(df)
    return df


def load_processed_df() -> pd.DataFrame:
    """Load the cleaned dataset saved to disk, if present."""
    return pd.read_csv(PROCESSED_DATA_PATH)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raw = load_raw_data()
    clean = preprocess(raw)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info("Cleaned data saved to %s (%d rows)", PROCESSED_DATA_PATH, len(clean))


if __name__ == "__main__":
    main()
