from typing import Optional

import pandas as pd
from langchain_core.tools import tool

from src.data_loading import load_companies
from src.task2_credit_agent.guardrail import check_guardrail

_companies_cache: Optional[pd.DataFrame] = None


def _companies() -> pd.DataFrame:
    global _companies_cache
    if _companies_cache is None:
        _companies_cache = load_companies()
    return _companies_cache


def _get_row(company_id: str) -> pd.Series:
    df = _companies()
    matches = df[df["CompanyID"] == company_id]
    if matches.empty:
        raise ValueError(f"Unknown company_id: {company_id}")
    return matches.iloc[0]


@tool
def get_financial_snapshot(company_id: str) -> dict:
    """Return core financial signals for a company: sales, budget, investments, founding year, status, rank."""
    row = _get_row(company_id)
    return {
        "sales_main_product": None if pd.isna(row["SalesOfMainProduct"]) else int(row["SalesOfMainProduct"]),
        "sales_other_product": None if pd.isna(row["SalesOfOtherProduct"]) else int(row["SalesOfOtherProduct"]),
        "monthly_budget": None if pd.isna(row["Monthly budget"]) else float(row["Monthly budget"]),
        "investments": None if pd.isna(row["Investments"]) else int(row["Investments"]),
        "year_founded": None if pd.isna(row["YearFounded"]) else int(row["YearFounded"]),
        "company_status": None if pd.isna(row["CompanyStatus"]) else str(row["CompanyStatus"]),
        "rank": None if pd.isna(row["Rank"]) else float(row["Rank"]),
    }


@tool
def get_engagement_metrics(company_id: str) -> dict:
    """Return client engagement/retention signals for a company, with explicit insufficient-data flags for sparse windowed fields."""
    row = _get_row(company_id)

    def _windowed(col: str):
        return None if pd.isna(row[col]) else float(row[col])

    total_active = row["TotalActiveClients"]
    returning = row["ReturningClient"]
    retention_rate = None
    if pd.notna(total_active) and pd.notna(returning):
        retention_rate = float(returning) / float(total_active) if total_active > 0 else 0.0

    return {
        "todays_clients": None if pd.isna(row["TodaysClients"]) else int(row["TodaysClients"]),
        "returning_clients": None if pd.isna(returning) else float(returning),
        "total_active_clients": None if pd.isna(total_active) else float(total_active),
        "retention_rate": retention_rate,
        "clients_last_7_days": _windowed("ClientsInTheLast7Days"),
        "clients_last_6_months": _windowed("ClientsInTheLast6Months"),
        "clients_last_12_months": _windowed("ClientsInTheLast12Months"),
        "visitors_last_7_days": _windowed("TotalClientsInTheLast7Days"),
        "visitors_last_6_months": _windowed("TotalClientsInTheLast6Months"),
        "visitors_last_12_months": _windowed("TotalClientsInTheLast12Months"),
        "note": "Windowed fields are null (None) when the source data has insufficient history for that field — several are 47-98% missing across the dataset; this is a real data-quality gap, not a computation error.",
    }


@tool
def check_guardrail_status(company_id: str) -> dict:
    """Check whether this company triggers a hard financial guardrail that would override any recommendation, regardless of other signals."""
    row = _get_row(company_id)
    fired, reason = check_guardrail(row)
    return {"guardrail_fired": fired, "reason": reason}


@tool
def compute_peer_benchmark(company_id: str) -> dict:
    """Compare a company's key financial/engagement metrics against the median and percentile of same-PrimaryType peers."""
    row = _get_row(company_id)
    df = _companies()
    peer_group_full = df[df["PrimaryType"] == row["PrimaryType"]]
    peer_group = df[(df["PrimaryType"] == row["PrimaryType"]) & (df["CompanyID"] != company_id)]

    def _percentile(col: str) -> dict:
        value = row[col]
        if pd.isna(value):
            return {"value": None, "peer_median": None, "percentile": None}
        peer_values = peer_group[col].dropna()
        percentile = float((peer_values < value).mean() * 100) if len(peer_values) > 0 else None
        return {
            "value": float(value),
            "peer_median": float(peer_values.median()) if len(peer_values) > 0 else None,
            "percentile": percentile,
        }

    total_sales = row["SalesOfMainProduct"] + row["SalesOfOtherProduct"]
    peer_sales = peer_group["SalesOfMainProduct"] + peer_group["SalesOfOtherProduct"]
    sales_percentile = float((peer_sales < total_sales).mean() * 100) if len(peer_sales) > 0 else None

    return {
        "primary_type": str(row["PrimaryType"]),
        "peer_group_size": int(len(peer_group_full)),
        "total_sales": {
            "value": float(total_sales),
            "peer_median": float(peer_sales.median()) if len(peer_sales) > 0 else None,
            "percentile": sales_percentile,
        },
        "investments": _percentile("Investments"),
        "total_active_clients": _percentile("TotalActiveClients"),
    }


TOOLS = [get_financial_snapshot, get_engagement_metrics, compute_peer_benchmark, check_guardrail_status]
