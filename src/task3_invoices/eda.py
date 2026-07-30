import pandas as pd


def dedupe_invoices(df: pd.DataFrame) -> pd.DataFrame:
    """Raw Invoices_users.parquet is 95% exact full-row duplicates (22,083,629
    raw rows -> 1,102,529 unique). Dedupe on every column first (safest — no
    assumptions about which subset of columns defines uniqueness), then drop
    account/accountid, which are constant across every row and carry zero
    information."""
    deduped = df.drop_duplicates()
    return deduped.drop(columns=["account", "accountid"])
