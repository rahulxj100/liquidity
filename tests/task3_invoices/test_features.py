import pandas as pd

from src.task3_invoices.features import build_trailing_features


def _invoices() -> pd.DataFrame:
    rows = [
        {"customerid": "cust_A", "amount": 10.0, "date": "2024-01-01"},
        {"customerid": "cust_A", "amount": 20.0, "date": "2024-02-01"},
        {"customerid": "cust_B", "amount": 50.0, "date": "2024-03-01"},
    ]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_build_trailing_features_aggregates_per_customer():
    result = build_trailing_features(_invoices(), cutoff_date=pd.Timestamp("2024-12-01"))
    row = result[result["customerid"] == "cust_A"].iloc[0]
    assert row["n_invoices_trailing"] == 2
    assert row["total_revenue_trailing"] == 30.0
    assert row["mean_invoice_amount"] == 15.0
    assert row["customer_tenure_days"] == 31


def test_build_trailing_features_excludes_forward_window():
    result = build_trailing_features(_invoices(), cutoff_date=pd.Timestamp("2024-01-15"))
    row = result[result["customerid"] == "cust_A"].iloc[0]
    assert row["n_invoices_trailing"] == 1


def test_build_trailing_features_days_since_last_invoice():
    result = build_trailing_features(_invoices(), cutoff_date=pd.Timestamp("2024-03-01"))
    row = result[result["customerid"] == "cust_A"].iloc[0]
    assert row["days_since_last_invoice"] == 29


def test_build_trailing_features_one_row_per_customer():
    result = build_trailing_features(_invoices(), cutoff_date=pd.Timestamp("2024-12-01"))
    assert len(result) == result["customerid"].nunique()
    assert len(result) == 2


from src.task3_invoices.features import build_feature_table


def _multi_customer_invoices() -> pd.DataFrame:
    rows = []
    for d in ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"]:
        rows.append({"customerid": "cust_monthly", "amount": 10.0, "date": d})
    rows.append({"customerid": "cust_onetime", "amount": 50.0, "date": "2024-01-15"})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_build_feature_table_merges_all_pieces():
    result = build_feature_table(_multi_customer_invoices(), cutoff_date=pd.Timestamp("2024-03-15"))
    assert "inferred_interval" in result.columns
    assert "interval_confidence" in result.columns
    assert "dollar_churn" in result.columns
    assert "n_invoices_trailing" in result.columns
    assert len(result) == result["customerid"].nunique()


def test_build_feature_table_one_time_customer_present():
    result = build_feature_table(_multi_customer_invoices(), cutoff_date=pd.Timestamp("2024-03-15"))
    row = result[result["customerid"] == "cust_onetime"].iloc[0]
    assert row["inferred_interval"] == "One-time"
    assert row["dollar_churn"] == 0.0
