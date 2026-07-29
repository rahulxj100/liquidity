import pandas as pd
import pytest

from src.task2_credit_agent import tools


@pytest.fixture
def peer_companies(monkeypatch):
    df = pd.DataFrame(
        [
            {"CompanyID": "COMPANY_A", "PrimaryType": "Pets", "SalesOfMainProduct": 100, "SalesOfOtherProduct": 0, "Investments": 5, "TotalActiveClients": 50.0},
            {"CompanyID": "COMPANY_B", "PrimaryType": "Pets", "SalesOfMainProduct": 50, "SalesOfOtherProduct": 0, "Investments": 2, "TotalActiveClients": 20.0},
            {"CompanyID": "COMPANY_C", "PrimaryType": "Pets", "SalesOfMainProduct": 10, "SalesOfOtherProduct": 0, "Investments": 0, "TotalActiveClients": 5.0},
            {"CompanyID": "COMPANY_D", "PrimaryType": "Banking", "SalesOfMainProduct": 1000, "SalesOfOtherProduct": 0, "Investments": 50, "TotalActiveClients": 500.0},
        ]
    )
    monkeypatch.setattr(tools, "load_companies", lambda: df)
    tools._companies_cache = None
    yield df
    tools._companies_cache = None


def test_peer_benchmark_uses_same_primary_type_only(peer_companies):
    result = tools.compute_peer_benchmark.invoke({"company_id": "COMPANY_A"})
    assert result["primary_type"] == "Pets"
    assert result["peer_group_size"] == 3


def test_peer_benchmark_percentile_is_top_of_group(peer_companies):
    result = tools.compute_peer_benchmark.invoke({"company_id": "COMPANY_A"})
    assert result["total_sales"]["percentile"] == 100.0


def test_peer_benchmark_percentile_is_bottom_of_group(peer_companies):
    result = tools.compute_peer_benchmark.invoke({"company_id": "COMPANY_C"})
    assert result["total_sales"]["percentile"] == 0.0


def test_tools_list_has_four_tools():
    assert len(tools.TOOLS) == 4
    names = {t.name for t in tools.TOOLS}
    assert names == {
        "get_financial_snapshot",
        "get_engagement_metrics",
        "compute_peer_benchmark",
        "check_guardrail_status",
    }
