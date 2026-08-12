"""Rule-based churn retention recommendations."""

import pandas as pd


def recommend(record: dict) -> str:
    """Return an actionable recommendation for a single customer record.

    ``record`` must be a dict with the same attribute names as the raw
    dataset (plus optionally a churn probability for context).
    """
    actions = []

    contract = str(record.get("Contract", ""))
    tenure = float(record.get("tenure", 0) or 0)
    monthly = float(record.get("MonthlyCharges", 0) or 0)
    online_security = str(record.get("OnlineSecurity", "No"))
    tech_support = str(record.get("TechSupport", "No"))
    payment = str(record.get("PaymentMethod", ""))
    prob = record.get("churn_probability")

    if contract == "Month-to-month":
        actions.append("Suggest switching to a 1-2 year contract to lock in pricing")
    if online_security == "No" or tech_support == "No":
        actions.append("Upsell the OnlineSecurity / TechSupport bundle (high churn drivers)")
    if monthly >= 70 and tenure < 24:
        actions.append("Offer a discount or loyalty program to offset high monthly charges")
    if payment == "Electronic check":
        actions.append("Promote autopay with a bill credit (electronic-check payers churn more)")
    if prob is not None and prob >= 0.75:
        actions.append("Flag for retention specialist follow-up (high-risk customer)")

    if not actions:
        actions.append("No immediate risk indicators - maintain standard engagement")

    return "; ".join(actions)


def recommend_batch(df: pd.DataFrame, prob_col: str = "churn_probability") -> pd.Series:
    """Apply :func:`recommend` across a DataFrame row-by-row."""
    if prob_col in df.columns:
        df = df.copy()
    else:
        df = df.copy()
        df[prob_col] = 0.0
    return df.apply(lambda row: recommend({**row.to_dict(), "churn_probability": row.get(prob_col)}), axis=1)


if __name__ == "__main__":
    sample = {
        "Contract": "Month-to-month",
        "tenure": 4,
        "MonthlyCharges": 89.9,
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
        "churn_probability": 0.81,
    }
    print(recommend(sample))
