import pandas as pd
import pytest

from src.task2_credit_agent import tools


@pytest.fixture
def sample_companies(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "CompanyID": "COMPANY_TEST1",
                "SalesOfMainProduct": 100,
                "SalesOfOtherProduct": 50,
                "Monthly budget": 200.0,
                "PrimaryType": "Pets",
                "Rank": 2.0,
                "YearFounded": 2015.0,
                "CompanyStatus": "Actively Seeking New Employees",
                "Investments": 3,
                "TodaysClients": 10,
                "ReturningClient": 4.0,
                "TotalActiveClients": 8.0,
                "ClientsInTheLast7Days": None,
                "ClientsInTheLast6Months": 5.0,
                "ClientsInTheLast12Months": 9.0,
                "TotalClientsInTheLast7Days": None,
                "TotalClientsInTheLast6Months": 20.0,
                "TotalClientsInTheLast12Months": 40.0,
            },
            {
                "CompanyID": "COMPANY_TEST2",
                "SalesOfMainProduct": 10,
                "SalesOfOtherProduct": 5,
                "Monthly budget": None,
                "PrimaryType": "Pets",
                "Rank": None,
                "YearFounded": None,
                "CompanyStatus": "Out of Business",
                "Investments": 0,
                "TodaysClients": 1,
                "ReturningClient": 0.0,
                "TotalActiveClients": 1.0,
                "ClientsInTheLast7Days": None,
                "ClientsInTheLast6Months": None,
                "ClientsInTheLast12Months": None,
                "TotalClientsInTheLast7Days": None,
                "TotalClientsInTheLast6Months": None,
                "TotalClientsInTheLast12Months": None,
            },
        ]
    )
    monkeypatch.setattr(tools, "load_companies", lambda: df)
    tools._companies_cache = None
    yield df
    tools._companies_cache = None


def test_get_financial_snapshot(sample_companies):
    result = tools.get_financial_snapshot.invoke({"company_id": "COMPANY_TEST1"})
    assert result["sales_main_product"] == 100
    assert result["investments"] == 3
    assert result["company_status"] == "Actively Seeking New Employees"


def test_get_financial_snapshot_handles_nulls(sample_companies):
    result = tools.get_financial_snapshot.invoke({"company_id": "COMPANY_TEST2"})
    assert result["monthly_budget"] is None
    assert result["rank"] is None
    assert result["year_founded"] is None


def test_get_financial_snapshot_unknown_company_raises(sample_companies):
    with pytest.raises(ValueError):
        tools.get_financial_snapshot.invoke({"company_id": "COMPANY_DOES_NOT_EXIST"})


def test_get_engagement_metrics_computes_retention(sample_companies):
    result = tools.get_engagement_metrics.invoke({"company_id": "COMPANY_TEST1"})
    assert result["retention_rate"] == 0.5


def test_get_engagement_metrics_flags_missing_windows(sample_companies):
    result = tools.get_engagement_metrics.invoke({"company_id": "COMPANY_TEST1"})
    assert result["clients_last_7_days"] is None
    assert result["clients_last_6_months"] == 5.0


def test_get_engagement_metrics_zero_active_clients_no_divide_error(sample_companies):
    result = tools.get_engagement_metrics.invoke({"company_id": "COMPANY_TEST2"})
    assert result["retention_rate"] == 0.0


def test_check_guardrail_status_tool(sample_companies):
    result = tools.check_guardrail_status.invoke({"company_id": "COMPANY_TEST2"})
    assert result["guardrail_fired"] is True
    assert "Out of Business" in result["reason"]
