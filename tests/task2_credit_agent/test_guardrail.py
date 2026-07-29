import pandas as pd

from src.task2_credit_agent.guardrail import check_guardrail


def test_guardrail_fires_on_out_of_business():
    row = pd.Series({"CompanyStatus": "Out of Business"})
    fired, reason = check_guardrail(row)
    assert fired is True
    assert "Out of Business" in reason


def test_guardrail_does_not_fire_on_active_status():
    row = pd.Series({"CompanyStatus": "Actively Seeking New Employees"})
    fired, reason = check_guardrail(row)
    assert fired is False
    assert reason == ""


def test_guardrail_does_not_fire_on_missing_status():
    row = pd.Series({"CompanyStatus": None})
    fired, reason = check_guardrail(row)
    assert fired is False
    assert reason == ""


def test_guardrail_does_not_fire_on_acquired_status():
    row = pd.Series({"CompanyStatus": "Acquired/Merged"})
    fired, reason = check_guardrail(row)
    assert fired is False
