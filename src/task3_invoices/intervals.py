import numpy as np
import pandas as pd

# Bucket edges are the midpoints between target interval lengths in days
# (Monthly=30, Quarterly=90, Semi-annual=180, Annual=365), plus a 1.5x-Annual
# outer bound beyond which a pattern is too sparse/inconsistent to call
# "Annual". There's no ground truth to validate these thresholds against
# (the assignment notes this explicitly) — documented as an assumption.
_MONTHLY_MAX = 60
_QUARTERLY_MAX = 135
_SEMI_ANNUAL_MAX = 272.5
_ANNUAL_MAX = 547.5


def bucket_interval(median_gap_days: float) -> str:
    if pd.isna(median_gap_days):
        return "One-time"
    if median_gap_days <= _MONTHLY_MAX:
        return "Monthly"
    if median_gap_days <= _QUARTERLY_MAX:
        return "Quarterly"
    if median_gap_days <= _SEMI_ANNUAL_MAX:
        return "Semi-annual"
    if median_gap_days <= _ANNUAL_MAX:
        return "Annual"
    return "Irregular"


def infer_intervals(invoices: pd.DataFrame, cutoff_date) -> pd.DataFrame:
    """One row per customer, using only invoices strictly before cutoff_date."""
    trailing = invoices[invoices["date"] < pd.Timestamp(cutoff_date)].sort_values(["customerid", "date"])

    def _per_customer(group: pd.DataFrame) -> pd.Series:
        dates = group["date"]
        amounts = group["amount"]
        if len(dates) < 2:
            median_gap = np.nan
        else:
            median_gap = float(dates.diff().dt.days.dropna().median())
        amount_cv = float(amounts.std() / amounts.mean()) if len(amounts) > 1 and amounts.mean() > 0 else 0.0
        return pd.Series(
            {
                "median_gap_days": median_gap,
                "amount_cv": amount_cv,
                "n_invoices_trailing": len(group),
            }
        )

    per_customer = trailing.groupby("customerid").apply(_per_customer, include_groups=False).reset_index()
    per_customer["inferred_interval"] = per_customer["median_gap_days"].apply(bucket_interval)
    per_customer["interval_confidence"] = np.where(
        per_customer["n_invoices_trailing"] < 2,
        0.5,
        1.0 / (1.0 + per_customer["amount_cv"]),
    )
    return per_customer[
        ["customerid", "inferred_interval", "interval_confidence", "median_gap_days", "n_invoices_trailing", "amount_cv"]
    ]
