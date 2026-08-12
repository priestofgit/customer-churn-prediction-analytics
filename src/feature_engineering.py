"""Feature engineering: tenure-based and service-based features."""

import logging

import pandas as pd

from src.config import (
    FEATURE_ENGINEERED_PATH,
    PROCESSED_DATA_PATH,
    SERVICE_YES_NO_COLUMNS,
    TARGET,
    TENURE_BUCKET_BINS,
    TENURE_BUCKET_LABELS,
)

logger = logging.getLogger(__name__)


def add_tenure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tenure buckets, new-customer flag and log-transformed tenure."""
    df = df.copy()
    df["tenure_bucket"] = pd.cut(
        df["tenure"], bins=TENURE_BUCKET_BINS, labels=TENURE_BUCKET_LABELS, right=True
    )
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    df["tenure_log"] = (df["tenure"] + 1).transform("log")
    return df


def add_service_features(df: pd.DataFrame) -> pd.DataFrame:
    """Counts of services and derived service-level indicators."""
    df = df.copy()
    svc = [c for c in SERVICE_YES_NO_COLUMNS if c in df.columns]

    df["num_services"] = (df[svc] == "Yes").sum(axis=1)
    unpaid = [c for c in svc if c not in ("MultipleLines", "StreamingTV", "StreamingMovies")]
    df["num_unpaid_services"] = (df[unpaid] == "No").sum(axis=1)
    df["avg_service_charges"] = df["MonthlyCharges"] / df["num_services"].clip(lower=1)
    df["contract_is_monthly"] = (df["Contract"] == "Month-to-month").astype(int)
    df["has_online_security"] = (df.get("OnlineSecurity", pd.Series("No", index=df.index)) == "Yes").astype(int)
    df["has_tech_support"] = (df.get("TechSupport", pd.Series("No", index=df.index)) == "Yes").astype(int)
    return df


def add_account_features(df: pd.DataFrame) -> pd.DataFrame:
    """Payment / billing features."""
    df = df.copy()
    df["autopay"] = (df["PaymentMethod"] != "Electronic check").astype(int)
    df["is_paperless"] = (df["PaperlessBilling"] == "Yes").astype(int)
    return df


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Optional interaction features."""
    df = df.copy()
    df["tenure_x_monthly_charges"] = df["tenure"] * df["MonthlyCharges"]
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature-engineering pass on a cleaned DataFrame."""
    df = add_tenure_features(df)
    df = add_service_features(df)
    df = add_account_features(df)
    df = add_interactions(df)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    clean = pd.read_csv(PROCESSED_DATA_PATH)
    engineered = engineer_features(clean)
    FEATURE_ENGINEERED_PATH.parent.mkdir(parents=True, exist_ok=True)
    engineered.to_csv(FEATURE_ENGINEERED_PATH, index=False)
    logger.info(
        "Engineered data saved to %s (%d rows x %d cols)",
        FEATURE_ENGINEERED_PATH,
        *engineered.shape,
    )


if __name__ == "__main__":
    main()
