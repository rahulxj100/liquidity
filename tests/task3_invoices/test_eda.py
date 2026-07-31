import pandas as pd

from src.task3_invoices.eda import dedupe_invoices, strip_setup_fees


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


def test_strip_setup_fees_removes_leading_one_dollar_invoice():
    df = pd.DataFrame(
        {
            "id": ["inv_1", "inv_2", "inv_3"],
            "customerid": ["cust_A"] * 3,
            "amount": [1.0, 348.0, 348.0],
            "date": pd.to_datetime(["2023-10-31", "2023-11-07", "2024-11-07"]),
        }
    )
    result = strip_setup_fees(df)
    assert len(result) == 2
    assert (result["amount"] == 348.0).all()


def test_strip_setup_fees_keeps_all_one_dollar_customer_untouched():
    # No "real" amount anywhere in this customer's history -> no evidence of
    # a setup-vs-recurring split, so nothing is stripped.
    df = pd.DataFrame(
        {
            "id": ["inv_1", "inv_2"],
            "customerid": ["cust_B"] * 2,
            "amount": [1.0, 1.0],
            "date": pd.to_datetime(["2023-01-01", "2023-02-01"]),
        }
    )
    result = strip_setup_fees(df)
    assert len(result) == 2


def test_strip_setup_fees_single_invoice_customer_untouched():
    df = pd.DataFrame(
        {
            "id": ["inv_1"],
            "customerid": ["cust_C"],
            "amount": [1.0],
            "date": pd.to_datetime(["2023-01-01"]),
        }
    )
    result = strip_setup_fees(df)
    assert len(result) == 1


def test_strip_setup_fees_does_not_affect_non_one_dollar_first_invoice():
    df = pd.DataFrame(
        {
            "id": ["inv_1", "inv_2"],
            "customerid": ["cust_D"] * 2,
            "amount": [50.0, 50.0],
            "date": pd.to_datetime(["2023-01-01", "2023-02-01"]),
        }
    )
    result = strip_setup_fees(df)
    assert len(result) == 2


def test_strip_setup_fees_only_strips_the_first_invoice_not_later_ones():
    # A later $1 invoice (not the customer's first) is not touched -- only
    # a LEADING $1 invoice is treated as a setup fee.
    df = pd.DataFrame(
        {
            "id": ["inv_1", "inv_2", "inv_3"],
            "customerid": ["cust_E"] * 3,
            "amount": [50.0, 1.0, 50.0],
            "date": pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"]),
        }
    )
    result = strip_setup_fees(df)
    assert len(result) == 3
