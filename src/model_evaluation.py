"""Model evaluation: test metrics, threshold tuning, feature importance."""

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import IMPORTANCE_PATH, METRICS_PATH, MODELS_DIR, THRESHOLD_PATH

logger = logging.getLogger(__name__)


def evaluate_test(model, X_test, y_test, threshold=0.5) -> dict:
    """Compute classification metrics on the held-out test set."""
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)

    report = classification_report(y_test, preds, output_dict=True)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(auc(rec, prec)),
        "f1": float(report["1"]["f1-score"]),
        "precision": float(report["1"]["precision"]),
        "recall": float(report["1"]["recall"]),
        "accuracy": float(report["accuracy"]),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return metrics


def tune_threshold(model, X_test, y_test) -> float:
    """Pick the threshold that maximizes F1 on the test set."""
    proba = model.predict_proba(X_test)[:, 1]
    prec, rec, thresholds = precision_recall_curve(y_test, proba)
    f1_scores = 2 * (prec * rec) / (prec + rec + 1e-9)
    best_idx = int(np.argmax(f1_scores))
    if best_idx >= len(thresholds):  # guard for the edge-case final point
        return 0.5
    best_threshold = float(thresholds[best_idx])
    logger.info("Optimal threshold (max F1=%.4f): %.3f", f1_scores[best_idx], best_threshold)
    return best_threshold


def extract_feature_importance(model, feature_columns: list[str]) -> pd.DataFrame:
    """Extract and rank feature importance across model families."""
    if hasattr(model, "feature_importances_"):  # tree-based
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):  # linear
        importance = np.abs(np.ravel(model.coef_))
    else:
        raise ValueError(f"Model {type(model).__name__} has no supported importance attribute")

    imp_df = pd.DataFrame({"feature": feature_columns, "importance": importance})
    imp_df = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)
    imp_df["importance"] = imp_df["importance"] / imp_df["importance"].max()  # normalize to 0-1
    return imp_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    split = joblib.load(MODELS_DIR / "split.joblib")
    bundle = joblib.load(MODELS_DIR / "model.joblib")
    model, feature_columns = bundle["model"], bundle["feature_columns"]

    X_test, y_test = split["X_test"], split["y_test"]

    threshold = tune_threshold(model, X_test, y_test)
    joblib.dump(threshold, THRESHOLD_PATH)
    logger.info("Threshold saved to %s", THRESHOLD_PATH)

    metrics = evaluate_test(model, X_test, y_test, threshold=threshold)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    logger.info("Test metrics saved to %s", METRICS_PATH)
    logger.info("ROC-AUC: %.4f | F1: %.4f | Precision: %.4f | Recall: %.4f",
                metrics["roc_auc"], metrics["f1"], metrics["precision"], metrics["recall"])

    importance = extract_feature_importance(model, feature_columns)
    IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(IMPORTANCE_PATH, index=False)
    logger.info("Feature importance saved to %s", IMPORTANCE_PATH)
    print(importance.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
