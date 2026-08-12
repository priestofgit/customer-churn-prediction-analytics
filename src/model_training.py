"""Model preparation, training and comparison of 4 classifiers."""

import logging
from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    COMPARISON_PATH,
    FEATURE_ENGINEERED_PATH,
    MODEL_NAMES,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    TARGET,
)

logger = logging.getLogger(__name__)


def encode_features(df: pd.DataFrame, known_columns: list | None = None) -> pd.DataFrame:
    """Turn a cleaned + engineered frame into a numeric model-ready matrix.

    Both the training and inference paths run the same transforms; when
    ``known_columns`` is given the result is reindexed to the stored training
    feature order (unknown/missing columns become 0).
    """
    df = df.copy()

    if TARGET in df.columns:
        df = df.drop(columns=[TARGET])

    yes_no = [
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
    for col in yes_no:
        if col in df.columns:
            df[col] = (df[col] == "Yes").astype(int)

    nominal = ["gender", "InternetService", "Contract", "PaymentMethod"]

    # One-hot encode nominal attributes (drops the original string columns).
    df = pd.get_dummies(df, columns=nominal, drop_first=False)
    # Drop the bucketized tenure category; the engineered numeric features carry
    # the signal and keeping it would be redundant/leaky for the model.
    df = df.drop(columns=[c for c in ["tenure_bucket"] if c in df.columns])

    if known_columns is not None:
        # Inference path: reproduce the exact training column set.
        df = df.reindex(columns=known_columns, fill_value=0)
    return df


def build_model_data(engineered_df: pd.DataFrame):
    """Return (X, y) numeric matrices from the engineered dataset."""
    y = engineered_df[TARGET].astype(int)
    X = encode_features(engineered_df)
    return X, y


@dataclass
class ModelResult:
    name: str
    model: object
    cv_auc: float
    cv_auc_std: float


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
    }


def compare_models(X, y) -> list[ModelResult]:
    """Run stratified 5-fold CV ROC-AUC for each model."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results: list[ModelResult] = []
    models = get_models()
    for name, model in models.items():
        logger.info("Cross-validating %s ...", name)
        scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
        results.append(ModelResult(name, model, float(scores.mean()), float(scores.std())))
        logger.info("%s CV ROC-AUC: %.4f (+/- %.4f)", name, scores.mean(), scores.std())
    return results


def save_comparison(results: list[ModelResult]) -> None:
    comp = pd.DataFrame(
        [
            {"model": r.name, "cv_roc_auc": round(r.cv_auc, 4), "cv_roc_auc_std": round(r.cv_auc_std, 4)}
            for r in results
        ]
    ).sort_values("cv_roc_auc", ascending=False)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    comp.to_csv(COMPARISON_PATH, index=False)
    logger.info("Comparison table saved to %s", COMPARISON_PATH)
    return comp


def get_feature_columns(X: pd.DataFrame) -> list[str]:
    return list(X.columns)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    engineered = pd.read_csv(FEATURE_ENGINEERED_PATH)
    X, y = build_model_data(engineered)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    results = compare_models(X_train, y_train)
    comparison = save_comparison(results)

    best = max(results, key=lambda r: r.cv_auc)
    logger.info("Best model by CV ROC-AUC: %s (%.4f)", best.name, best.cv_auc)

    # cross_val_score clones estimators internally, so fit the final model
    # on the full training set before persisting it.
    best_model = get_models()[best.name]
    best_model.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(
        {
            "name": best.name,
            "model": best_model,
            "feature_columns": get_feature_columns(X_train),
        },
        MODELS_DIR / "model.joblib",
    )
    logger.info("Best model saved to %s", MODELS_DIR / "model.joblib")

    # Persist the split too so evaluation.py uses the same test set.
    joblib.dump({"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}, MODELS_DIR / "split.joblib")


if __name__ == "__main__":
    main()
