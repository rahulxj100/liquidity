import pandas as pd

from config import DATA_RAW


def load_landlords() -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW / "Landlords.parquet")


def load_companies() -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW / "Companies.parquet")


def load_invoices() -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW / "Invoices_users.parquet")
