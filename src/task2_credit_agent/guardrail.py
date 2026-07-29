import pandas as pd


def check_guardrail(row: pd.Series) -> tuple[bool, str]:
    """Hard financial guardrail: a company that is no longer operating cannot
    sensibly receive growth capital, regardless of any other signal or what
    the LLM agent concluded on its own. Returns (fired, reason) — reason is
    "" when the guardrail does not fire."""
    status = row.get("CompanyStatus")
    if pd.notna(status) and status == "Out of Business":
        return True, "CompanyStatus is 'Out of Business' — growth capital cannot be extended to a non-operating business."
    return False, ""
