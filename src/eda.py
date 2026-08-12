"""Exploratory data analysis: report + charts across 15+ attributes."""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CHARTS_DIR, EDA_REPORT_PATH, PROCESSED_DATA_PATH, TARGET

logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]


def churn_rate_by(df: pd.DataFrame, col: str) -> pd.Series:
    """Churn rate per category of ``col``."""
    rate = df.groupby(col)[TARGET].mean() * 100
    return rate.sort_values(ascending=False)


def plot_churn_rate_bars(df: pd.DataFrame, col: str, ax: plt.Axes) -> None:
    rate = churn_rate_by(df, col)
    sns.barplot(x=rate.index.astype(str), y=rate.values, hue=rate.index.astype(str), ax=ax, palette="Reds", legend=False)
    ax.set_title(f"Churn rate by {col}")
    ax.set_ylabel("Churn rate (%)")
    ax.tick_params(axis="x", rotation=45)


def plot_numeric_distributions(df: pd.DataFrame, col: str, ax: plt.Axes) -> None:
    for value, label, color in [(0, "No churn", "steelblue"), (1, "Churn", "crimson")]:
        subset = df[df[TARGET] == value][col]
        sns.kdeplot(subset, ax=ax, label=label, color=color, fill=True, alpha=0.25)
    ax.set_title(f"{col} distribution by churn")
    ax.set_xlabel(col)


def generate_charts(df: pd.DataFrame) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # Categorical churn-rate grid
    n_cols = 4
    n_rows = int(np.ceil(len(CATEGORICAL_FEATURES) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, CATEGORICAL_FEATURES):
        plot_churn_rate_bars(df, col, ax)
    for ax in axes[len(CATEGORICAL_FEATURES):]:
        ax.axis("off")
    fig.suptitle("Churn rate across categorical attributes", fontsize=16)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "churn_rate_by_category.png", dpi=110)
    plt.close(fig)
    logger.info("Saved churn_rate_by_category.png")

    # Numeric distributions
    fig, axes = plt.subplots(1, len(NUMERIC_FEATURES), figsize=(5 * len(NUMERIC_FEATURES), 4))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, NUMERIC_FEATURES):
        plot_numeric_distributions(df, col, ax)
    fig.suptitle("Numeric feature distributions by churn", fontsize=16)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "numeric_distributions.png", dpi=110)
    plt.close(fig)
    logger.info("Saved numeric_distributions.png")

    # Correlation heatmap (numeric only)
    numeric_df = df[NUMERIC_FEATURES + [TARGET]].copy()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Numeric feature correlations")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "correlation_heatmap.png", dpi=110)
    plt.close(fig)
    logger.info("Saved correlation_heatmap.png")


def write_report(df: pd.DataFrame) -> None:
    lines = []
    lines.append("# Telco Churn - EDA Report\n")
    lines.append(f"- Rows: **{len(df)}** | Columns: **{df.shape[1]}**")
    lines.append(f"- Churn rate: **{df[TARGET].mean() * 100:.2f}%** "
                 f"({int(df[TARGET].sum())} of {len(df)} customers)\n")

    lines.append("## Key churn drivers (churn rate by attribute)\n")
    for col in CATEGORICAL_FEATURES:
        rate = churn_rate_by(df, col)
        top = rate.index[0]
        top_rate = rate.iloc[0]
        bottom = rate.index[-1]
        bottom_rate = rate.iloc[-1]
        lines.append(
            f"- **{col}**: highest churn for `{top}` ({top_rate:.1f}%) "
            f"vs `{bottom}` ({bottom_rate:.1f}%)"
        )

    lines.append("\n## Numeric insights\n")
    lines.append(f"- Median tenure: **{df['tenure'].median():.0f}** months (churners: "
                 f"**{df.loc[df[TARGET] == 1, 'tenure'].median():.0f}**)")
    lines.append(f"- Median monthly charges: **${df['MonthlyCharges'].median():.1f}** "
                 f"(churners: **${df.loc[df[TARGET] == 1, 'MonthlyCharges'].median():.1f}**)")
    lines.append(f"- Median total charges: **${df['TotalCharges'].median():.1f}**")

    report = "\n".join(lines)
    EDA_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDA_REPORT_PATH.write_text(report, encoding="utf-8")
    logger.info("EDA report written to %s", EDA_REPORT_PATH)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    generate_charts(df)
    write_report(df)
    print(EDA_REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
