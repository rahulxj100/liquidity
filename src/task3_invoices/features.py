import pandas as pd

from src.task3_invoices.churn import compute_dollar_churn
from src.task3_invoices.intervals import infer_intervals


def build_trailing_features(invoices: pd.DataFrame, cutoff_date) -> pd.DataFrame:
    """One row per customer, using only invoices strictly before cutoff_date."""
    trailing = invoices[invoices["date"] < pd.Timestamp(cutoff_date)]

    grouped = (
        trailing.groupby("customerid")
        .agg(
            n_invoices_trailing=("amount", "size"),
            total_revenue_trailing=("amount", "sum"),
            mean_invoice_amount=("amount", "mean"),
            first_invoice_date=("date", "min"),
            last_invoice_date=("date", "max"),
        )
        .reset_index()
    )

    grouped["customer_tenure_days"] = (grouped["last_invoice_date"] - grouped["first_invoice_date"]).dt.days
    grouped["days_since_last_invoice"] = (pd.Timestamp(cutoff_date) - grouped["last_invoice_date"]).dt.days

    return grouped[
        [
            "customerid",
            "n_invoices_trailing",
            "total_revenue_trailing",
            "mean_invoice_amount",
            "customer_tenure_days",
            "days_since_last_invoice",
        ]
    ]


def build_feature_table(invoices: pd.DataFrame, cutoff_date) -> pd.DataFrame:
    """One row per customer: trailing features + inferred interval + dollar churn target."""
    interval_df = infer_intervals(invoices, cutoff_date)
    feature_df = build_trailing_features(invoices, cutoff_date)
    churn_df = compute_dollar_churn(invoices, cutoff_date, interval_df)

    table = feature_df.merge(
        interval_df[["customerid", "inferred_interval", "interval_confidence"]], on="customerid", how="inner"
    )
    table = table.merge(
        churn_df[["customerid", "dollar_churn", "expected_forward_revenue", "actual_forward_revenue"]],
        on="customerid",
        how="inner",
    )
    return table
