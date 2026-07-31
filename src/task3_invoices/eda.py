import pandas as pd


def dedupe_invoices(df: pd.DataFrame) -> pd.DataFrame:
    """Raw Invoices_users.parquet is 95% exact full-row duplicates (22,083,629
    raw rows -> 1,102,529 unique). Dedupe on every column first (safest — no
    assumptions about which subset of columns defines uniqueness), then drop
    account/accountid, which are constant across every row and carry zero
    information."""
    deduped = df.drop_duplicates()
    return deduped.drop(columns=["account", "accountid"])


def strip_setup_fees(df: pd.DataFrame) -> pd.DataFrame:
    """For each customer, if their earliest invoice is exactly $1.00 and at
    least one later invoice is a different amount, treat the $1 invoice as a
    one-time setup fee and drop it — it's not part of the recurring billing
    pattern, and including it distorts trailing mean/gap calculations
    downstream (found via EDA: ~82% of multi-invoice customers start with a
    $1 charge, and of those, ~43% have a distinguishable recurring amount
    after it — e.g. $1 then three $348 invoices a year apart). Customers
    whose entire invoice history is $1 are left untouched, since there's no
    evidence of a setup-vs-recurring split for them — they may genuinely be
    $1-only customers, not setup-fee-then-real-billing customers."""
    sorted_df = df.sort_values(["customerid", "date"])
    is_first = ~sorted_df["customerid"].duplicated(keep="first")
    first_amount = sorted_df.groupby("customerid")["amount"].transform("first")
    has_real_amount = sorted_df.groupby("customerid")["amount"].transform(lambda s: (s != 1.0).any())

    is_setup_fee = is_first & (first_amount == 1.0) & has_real_amount
    return sorted_df[~is_setup_fee]
