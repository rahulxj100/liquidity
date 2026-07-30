import pandas as pd

FORWARD_WINDOW_DAYS = 180


def compute_dollar_churn(invoices: pd.DataFrame, cutoff_date, interval_df: pd.DataFrame) -> pd.DataFrame:
    """One row per customer in interval_df. expected_forward_revenue is derived
    from the customer's own trailing median_gap_days directly (periods = 180 /
    median_gap_days), not a bucket midpoint, so Irregular/Annual customers get
    a well-defined value rather than an undefined one."""
    cutoff_date = pd.Timestamp(cutoff_date)
    forward_end = cutoff_date + pd.Timedelta(days=FORWARD_WINDOW_DAYS)

    trailing = invoices[invoices["date"] < cutoff_date]
    forward = invoices[(invoices["date"] >= cutoff_date) & (invoices["date"] < forward_end)]

    trailing_mean = trailing.groupby("customerid")["amount"].mean().rename("mean_invoice_amount_trailing")
    forward_revenue = forward.groupby("customerid")["amount"].sum().rename("actual_forward_revenue")

    result = interval_df[["customerid", "median_gap_days", "inferred_interval"]].merge(
        trailing_mean, on="customerid", how="left"
    )
    result["mean_invoice_amount_trailing"] = result["mean_invoice_amount_trailing"].fillna(0.0)
    result = result.merge(forward_revenue, on="customerid", how="left")
    result["actual_forward_revenue"] = result["actual_forward_revenue"].fillna(0.0)

    def _expected_forward_revenue(row) -> float:
        if row["inferred_interval"] == "One-time" or pd.isna(row["median_gap_days"]) or row["median_gap_days"] <= 0:
            return 0.0
        periods = FORWARD_WINDOW_DAYS / row["median_gap_days"]
        return periods * row["mean_invoice_amount_trailing"]

    result["expected_forward_revenue"] = result.apply(_expected_forward_revenue, axis=1)
    result["dollar_churn"] = result["expected_forward_revenue"] - result["actual_forward_revenue"]

    return result[["customerid", "expected_forward_revenue", "actual_forward_revenue", "dollar_churn"]]
