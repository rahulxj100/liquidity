import pandas as pd

from src.task3_invoices.eda import dedupe_invoices


def test_dedupe_removes_exact_duplicate_rows():
    df = pd.DataFrame(
        {
            "id": ["ch_1", "ch_1", "ch_2"],
            "account": ["main", "main", "main"],
            "accountid": ["511_main", "511_main", "511_main"],
            "customerid": ["cust_A", "cust_A", "cust_B"],
            "amount": [1.0, 1.0, 348.0],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02"]),
        }
    )
    result = dedupe_invoices(df)
    assert len(result) == 2


def test_dedupe_drops_account_and_accountid_columns():
    df = pd.DataFrame(
        {
            "id": ["ch_1"],
            "account": ["main"],
            "accountid": ["511_main"],
            "customerid": ["cust_A"],
            "amount": [1.0],
            "date": pd.to_datetime(["2023-01-01"]),
        }
    )
    result = dedupe_invoices(df)
    assert "account" not in result.columns
    assert "accountid" not in result.columns
    assert set(result.columns) == {"id", "customerid", "amount", "date"}


def test_dedupe_keeps_rows_with_same_id_but_different_data():
    df = pd.DataFrame(
        {
            "id": ["ch_1", "ch_1"],
            "account": ["main", "main"],
            "accountid": ["511_main", "511_main"],
            "customerid": ["cust_A", "cust_A"],
            "amount": [1.0, 5.0],
            "date": pd.to_datetime(["2023-01-01", "2023-02-01"]),
        }
    )
    result = dedupe_invoices(df)
    assert len(result) == 2
