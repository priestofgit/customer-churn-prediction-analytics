"""Customer Churn Prediction Web App - Streamlit 5-tab dashboard.

Run: streamlit run app/app.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    CHARTS_DIR,
    COMPARISON_PATH,
    EDA_REPORT_PATH,
    METRICS_PATH,
    PREDICTION_LOG_PATH,
    PROCESSED_DATA_PATH,
    IMPORTANCE_PATH,
    RAW_DATA_PATH,
)
from src.predict import (
    export_results,
    load_artifacts,
    log_predictions,
    predict_from_features,
    raw_records_to_features,
    read_prediction_log,
)
from src.recommendation import recommend, recommend_batch

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

FEATURES = pd.read_csv(PROCESSED_DATA_PATH)


@st.cache_resource
def load_bundle():
    return load_artifacts()


@st.cache_data
def load_data():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    raw_ids = pd.read_csv(RAW_DATA_PATH, usecols=["customerID"])
    if len(raw_ids) == len(df):
        df["customerID"] = raw_ids["customerID"].values
    else:
        df["customerID"] = ["CUSTOMER-" + str(i).zfill(4) for i in range(len(df))]
    return df


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH)


def churn_gauge(prob: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#d62728" if prob >= 0.5 else "#2ca02c"},
                "steps": [
                    {"range": [0, 30], "color": "#c7e9c0"},
                    {"range": [30, 60], "color": "#fde0a0"},
                    {"range": [60, 100], "color": "#f4a582"},
                ],
            },
            title={"text": "Churn probability"},
        )
    )
    fig.update_layout(height=300, margin=dict(l=40, r=40, t=60, b=20))
    return fig


def build_single_record() -> pd.DataFrame:
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
    with c2:
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"],
            disabled=(phone == "No"),
        )
        online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_bkp = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    with c3:
        device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_mv = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    c4, c5, c6 = st.columns(3)
    with c4:
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
    with c5:
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=300.0, value=70.0, step=0.5)
        total = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=round(monthly * max(tenure, 1), 2),
            step=0.5,
        )
    with c6:
        st.markdown("")
        st.caption("Charges are auto-computed where possible.")

    record = {
        "customerID": "single-input",
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_bkp,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_mv,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }
    return pd.DataFrame([record])


def tab_overview() -> None:
    st.header("Overview")
    df = load_data()
    metrics = load_metrics()
    comp = load_comparison()
    bundle = load_bundle()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total customers", f"{len(df):,}")
    c2.metric("Churn rate", f"{df['Churn'].mean() * 100:.2f}%")
    c3.metric("Avg monthly charges", f"${df['MonthlyCharges'].mean():.2f}")
    c4.metric("Avg tenure", f"{df['tenure'].mean():.1f} mo")
    c5.metric("Model ROC-AUC", f"{metrics['roc_auc']:.3f}")

    st.subheader(f"Active model: {bundle['model_name']} "
                 f"(threshold {bundle['threshold']:.2f})")
    st.dataframe(comp, use_container_width=True)

    st.subheader("Customers most at risk")
    risk = (
        df.sample(min(500, len(df)), random_state=1)
        .assign(churn_probability=np.nan)
        .copy()
    )
    risk_features = raw_records_to_features(risk)
    scores = predict_from_features(risk_features)
    risk["churn_probability"] = scores["churn_probability"].values
    risk["prediction"] = scores["prediction"].values
    top_risk = risk.sort_values("churn_probability", ascending=False).head(10)
    st.dataframe(
        top_risk[
            [
                "customerID",
                "Contract",
                "tenure",
                "MonthlyCharges",
                "PaymentMethod",
                "churn_probability",
                "prediction",
            ]
        ],
        use_container_width=True,
    )

    st.subheader("Recent predictions")
    log = read_prediction_log(10)
    if log.empty:
        st.info("No predictions logged yet. Use the Churn Prediction tab to score a customer.")
    else:
        st.dataframe(log, use_container_width=True)


def tab_predict() -> None:
    st.header("Churn Prediction")
    bundle = load_bundle()
    st.caption(f"Model: **{bundle['model_name']}** | Threshold: {bundle['threshold']:.2f}")

    with st.form("prediction_form"):
        record_df = build_single_record()
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        features = raw_records_to_features(record_df)
        scores = predict_from_features(features)
        prob = float(scores["churn_probability"].iloc[0])
        pred = int(scores["prediction"].iloc[0])

        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(churn_gauge(prob), use_container_width=True)
        with c2:
            verdict = "⚠️ HIGH RISK - likely to churn" if pred == 1 else "✅ LOW RISK - likely to stay"
            st.markdown(f"### {verdict}")
            st.metric("Churn probability", f"{prob * 100:.1f}%")
            rec = recommend({**record_df.iloc[0].to_dict(), "churn_probability": prob})
            st.info(f"**Recommendation:** {rec}")

        logged = record_df.iloc[0].to_dict()
        log_predictions(
            pd.DataFrame(
                [
                    {
                        "customer_id": logged.get("customerID", "single-input"),
                        "churn_probability": round(prob, 4),
                        "prediction": pred,
                        "features": json.dumps(logged),
                    }
                ]
            )
        )
        st.success("Prediction logged.")


def tab_importance() -> None:
    st.header("Feature Importance")
    imp = load_importance()
    top_n = st.slider("Top-N features", 5, min(25, len(imp)), 15)
    top = imp.head(top_n).sort_values("importance", ascending=True)

    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Reds",
        title=f"Top {top_n} most influential features",
        labels={"importance": "Normalized importance"},
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model coefficients (Logistic Regression view)")
    st.dataframe(imp.head(20), use_container_width=True)


def tab_explore() -> None:
    st.header("Explore & Insights")
    df = load_data()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        contracts = st.multiselect("Contract", df["Contract"].unique(), default=list(df["Contract"].unique()))
    with c2:
        internet = st.multiselect(
            "Internet Service", df["InternetService"].unique(), default=list(df["InternetService"].unique())
        )
    with c3:
        tenure_range = st.slider("Tenure range (months)", 0, int(df["tenure"].max()), (0, int(df["tenure"].max())))
    with c4:
        payment = st.multiselect(
            "Payment Method", df["PaymentMethod"].unique(), default=list(df["PaymentMethod"].unique())
        )

    filtered = df[
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internet)
        & df["tenure"].between(*tenure_range)
        & df["PaymentMethod"].isin(payment)
    ]

    if filtered.empty:
        st.warning("No customers match the selected filters.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Filtered customers", f"{len(filtered):,}")
    c2.metric("Churn rate", f"{filtered['Churn'].mean() * 100:.2f}%")
    c3.metric("Avg monthly charges", f"${filtered['MonthlyCharges'].mean():.2f}")

    col1, col2 = st.columns(2)
    with col1:
        rate = filtered.groupby("Contract")["Churn"].mean().sort_values() * 100
        fig = px.bar(
            x=rate.index.astype(str),
            y=rate.values,
            color=rate.values,
            color_continuous_scale="Reds",
            labels={"x": "Contract", "y": "Churn rate (%)"},
            title="Churn rate by contract",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        rate = filtered.groupby("PaymentMethod")["Churn"].mean().sort_values() * 100
        fig = px.bar(
            x=rate.index.astype(str),
            y=rate.values,
            color=rate.values,
            color_continuous_scale="Reds",
            labels={"x": "Payment method", "y": "Churn rate (%)"},
            title="Churn rate by payment method",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Churn by tenure bucket")
    df_buckets = filtered.copy()
    df_buckets["tenure_bucket"] = pd.cut(
        df_buckets["tenure"], bins=[0, 6, 12, 24, 36, float("inf")],
        labels=["0-6", "7-12", "13-24", "25-36", "37+"],
    )
    bucket_rate = df_buckets.groupby("tenure_bucket", observed=True)["Churn"].mean() * 100
    fig = px.line(
        x=bucket_rate.index.astype(str),
        y=bucket_rate.values,
        markers=True,
        labels={"x": "Tenure (months)", "y": "Churn rate (%)"},
        title="Churn rate by tenure bucket",
    )
    st.plotly_chart(fig, use_container_width=True)


def tab_batch() -> None:
    st.header("Batch CSV Upload")
    st.caption(
        "Upload a CSV matching the Telco dataset columns. Expected columns: "
        "customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, "
        "MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, "
        "TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, "
        "PaymentMethod, MonthlyCharges, TotalCharges."
    )

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
            return

        expected = [
            "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges",
        ]
        missing = [c for c in expected if c not in raw.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
            return

        raw["customerID"] = raw.get("customerID", "batch-" + raw.index.astype(str))
        features = raw_records_to_features(raw)
        scores = predict_from_features(features)
        results = raw.copy()
        results["churn_probability"] = scores["churn_probability"].values
        results["prediction"] = scores["prediction"].values
        results["recommendation"] = recommend_batch(results).values

        st.subheader(f"Scored {len(results)} customers")
        c1, c2, c3 = st.columns(3)
        c1.metric("At risk (predicted churn)", int(results["prediction"].sum()))
        c2.metric("Share at risk", f"{results['prediction'].mean() * 100:.1f}%")
        c3.metric("Avg risk probability", f"{results['churn_probability'].mean():.3f}")

        st.dataframe(results, use_container_width=True)

        log_predictions(
            pd.DataFrame(
                {
                    "customer_id": results["customerID"].astype(str),
                    "churn_probability": results["churn_probability"],
                    "prediction": results["prediction"],
                    "features": results["customerID"].astype(str).map(
                        lambda c: json.dumps({"customerID": c})
                    ),
                }
            )
        )

        st.download_button(
            label="Download scored CSV",
            data=export_results(results),
            file_name="churn_predictions.csv",
            mime="text/csv",
        )


def tab_log() -> None:
    st.header("Prediction Log")
    log = read_prediction_log(100)
    if log.empty:
        st.info("No predictions logged yet.")
    else:
        st.dataframe(log, use_container_width=True)
        st.download_button(
            label="Download log CSV",
            data=export_results(log),
            file_name="predictions_log.csv",
            mime="text/csv",
        )


def main() -> None:
    st.sidebar.title("📉 Churn Predictor")
    st.sidebar.markdown("Customer retention analytics dashboard")
    try:
        bundle = load_bundle()
        st.sidebar.info(f"Model: **{bundle['model_name']}**\n\nThreshold: {bundle['threshold']:.2f}")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Model not loaded: {exc}. Run `python -m src.model_training` first.")

    tabs = st.tabs(
        ["📈 Overview", "🔮 Churn Prediction", "📊 Feature Importance", "🔍 Explore", "📤 Batch Upload"]
    )
    with tabs[0]:
        tab_overview()
    with tabs[1]:
        tab_predict()
    with tabs[2]:
        tab_importance()
    with tabs[3]:
        tab_explore()
    with tabs[4]:
        tab_batch()


if __name__ == "__main__":
    main()
