import pandas as pd

from src.task3_invoices.churn import compute_dollar_churn


def test_compute_dollar_churn_one_time_customer_has_zero_expected():
    invoices = pd.DataFrame(
        {
            "customerid": ["cust_onetime"],
            "amount": [50.0],
            "date": pd.to_datetime(["2024-01-01"]),
        }
    )
    interval_df = pd.DataFrame(
        {
            "customerid": ["cust_onetime"],
            "median_gap_days": [float("nan")],
            "inferred_interval": ["One-time"],
        }
    )
    result = compute_dollar_churn(invoices, cutoff_date=pd.Timestamp("2024-06-01"), interval_df=interval_df)
    row = result.iloc[0]
    assert row["expected_forward_revenue"] == 0.0
    assert row["actual_forward_revenue"] == 0.0
    assert row["dollar_churn"] == 0.0


def test_compute_dollar_churn_monthly_customer_who_stops_paying():
    invoices = pd.DataFrame(
        {
            "customerid": ["cust_monthly"] * 3,
            "amount": [10.0, 10.0, 10.0],
            "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
        }
    )
    interval_df = pd.DataFrame(
        {"customerid": ["cust_monthly"], "median_gap_days": [30.0], "inferred_interval": ["Monthly"]}
    )
    result = compute_dollar_churn(invoices, cutoff_date=pd.Timestamp("2024-03-15"), interval_df=interval_df)
    row = result.iloc[0]
    # 180/30 = 6 expected periods * mean_invoice_amount_trailing(10.0) = 60.0
    assert row["expected_forward_revenue"] == 60.0
    assert row["actual_forward_revenue"] == 0.0
    assert row["dollar_churn"] == 60.0


def test_compute_dollar_churn_customer_who_mostly_keeps_paying():
    trailing_dates = ["2024-01-01", "2024-02-01", "2024-03-01"]
    forward_dates = ["2024-04-01", "2024-05-01", "2024-06-01", "2024-07-01", "2024-08-01"]
    all_dates = trailing_dates + forward_dates
    invoices = pd.DataFrame(
        {
            "customerid": ["cust_monthly"] * len(all_dates),
            "amount": [10.0] * len(all_dates),
            "date": pd.to_datetime(all_dates),
        }
    )
    interval_df = pd.DataFrame(
        {"customerid": ["cust_monthly"], "median_gap_days": [30.0], "inferred_interval": ["Monthly"]}
    )
    result = compute_dollar_churn(invoices, cutoff_date=pd.Timestamp("2024-03-15"), interval_df=interval_df)
    row = result.iloc[0]
    assert row["expected_forward_revenue"] == 60.0
    assert row["actual_forward_revenue"] == 50.0
    assert row["dollar_churn"] == 10.0


def test_compute_dollar_churn_ignores_invoices_beyond_180_day_window():
    trailing_dates = ["2024-01-01", "2024-02-01"]
    # this forward invoice is >180 days after the 2024-03-15 cutoff (forward_end == 2024-09-11)
    far_future_date = "2024-12-01"
    invoices = pd.DataFrame(
        {
            "customerid": ["cust_monthly"] * 3,
            "amount": [10.0, 10.0, 999.0],
            "date": pd.to_datetime(trailing_dates + [far_future_date]),
        }
    )
    interval_df = pd.DataFrame(
        {"customerid": ["cust_monthly"], "median_gap_days": [30.0], "inferred_interval": ["Monthly"]}
    )
    result = compute_dollar_churn(invoices, cutoff_date=pd.Timestamp("2024-03-15"), interval_df=interval_df)
    row = result.iloc[0]
    assert row["actual_forward_revenue"] == 0.0
