import pandas as pd

from src.task3_invoices.intervals import bucket_interval, infer_intervals


def test_bucket_interval_monthly():
    assert bucket_interval(30) == "Monthly"


def test_bucket_interval_quarterly():
    assert bucket_interval(90) == "Quarterly"


def test_bucket_interval_semi_annual():
    assert bucket_interval(180) == "Semi-annual"


def test_bucket_interval_annual():
    assert bucket_interval(365) == "Annual"


def test_bucket_interval_irregular():
    assert bucket_interval(900) == "Irregular"


def test_bucket_interval_nan_is_one_time():
    assert bucket_interval(float("nan")) == "One-time"


def _make_invoices() -> pd.DataFrame:
    rows = []
    for d in ["2024-01-01", "2024-02-01", "2024-03-02", "2024-04-01"]:
        rows.append({"customerid": "cust_monthly", "amount": 10.0, "date": d})
    rows.append({"customerid": "cust_onetime", "amount": 50.0, "date": "2024-01-15"})
    for d in ["2022-01-01", "2023-01-01", "2024-01-01"]:
        rows.append({"customerid": "cust_annual", "amount": 100.0, "date": d})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["id"] = [f"inv_{i}" for i in range(len(df))]
    return df


def test_infer_intervals_classifies_monthly_customer():
    result = infer_intervals(_make_invoices(), cutoff_date=pd.Timestamp("2024-12-01"))
    row = result[result["customerid"] == "cust_monthly"].iloc[0]
    assert row["inferred_interval"] == "Monthly"


def test_infer_intervals_classifies_one_time_customer():
    result = infer_intervals(_make_invoices(), cutoff_date=pd.Timestamp("2024-12-01"))
    row = result[result["customerid"] == "cust_onetime"].iloc[0]
    assert row["inferred_interval"] == "One-time"
    assert pd.isna(row["median_gap_days"])


def test_infer_intervals_classifies_annual_customer():
    result = infer_intervals(_make_invoices(), cutoff_date=pd.Timestamp("2024-12-01"))
    row = result[result["customerid"] == "cust_annual"].iloc[0]
    assert row["inferred_interval"] == "Annual"


def test_infer_intervals_respects_cutoff_date():
    # cutoff before 3 of cust_monthly's 4 invoices -> only 1 trailing invoice -> One-time
    result = infer_intervals(_make_invoices(), cutoff_date=pd.Timestamp("2024-01-15"))
    row = result[result["customerid"] == "cust_monthly"].iloc[0]
    assert row["inferred_interval"] == "One-time"


def test_infer_intervals_confidence_is_high_for_consistent_amounts():
    result = infer_intervals(_make_invoices(), cutoff_date=pd.Timestamp("2024-12-01"))
    row = result[result["customerid"] == "cust_monthly"].iloc[0]
    # cust_monthly always pays 10.0 -> amount_cv == 0 -> confidence == 1.0
    assert row["interval_confidence"] == 1.0
