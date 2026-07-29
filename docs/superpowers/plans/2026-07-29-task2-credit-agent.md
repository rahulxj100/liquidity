# Task 2 Credit Assessment Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an LLM-powered credit assessment agent (LangGraph + Anthropic Claude) that takes a `CompanyID`, reasons over tool-computed financial/engagement/peer signals, and produces a structured `Continue`/`Review`/`No-Go` recommendation with confidence and rationale — with a hard, structurally-enforced guardrail that overrides the LLM regardless of its own conclusion, demonstrated on 3 profiles, and presented via a Streamlit app.

**Architecture:** LangGraph `StateGraph`: `agent` node (Claude tool-calling loop, terminates by calling a `submit_assessment` tool) → `extract_assessment` node (pulls structured output from the tool call) → `guardrail` node (pure Python, reads raw `CompanyStatus` directly, overrides if `Out of Business`) → `END`. Tools and guardrail are pure functions tested with pytest against synthetic fixtures; the agent/demo/Streamlit layers (real API calls, non-deterministic) are verified by manual run-and-inspect.

**Tech Stack:** `langgraph`, `langchain-anthropic`, `anthropic`, `streamlit`, `python-dotenv`, `pytest` (new); reuses `pandas`, `config.py`, `src/data_loading.py` from Task 1.

## Global Constraints

- Data source is `Companies.parquet` only (same file as Task 1) — no other data files for this task.
- At least 3 tools the agent can invoke during reasoning (assignment requirement).
- At least one hard financial guardrail that overrides the LLM's recommendation "regardless of its output" (assignment requirement) — must be structurally guaranteed, not merely prompted.
- Demonstrate on at least 3 company profiles, including at least one where the guardrail fires (assignment requirement).
- Show the agent's reasoning steps, not just final output (assignment requirement).
- Streamlit app: select a company, trigger the agent, view recommendation/confidence/rationale/key signals (assignment requirement).
- Mini report must address: how the guardrail/threshold was chosen; how to evaluate agent quality at scale; what to monitor in production for drift (assignment requirement, verbatim from `DS_Assignment.md`).
- `ANTHROPIC_API_KEY` is read from environment via `python-dotenv` + a local `.env` file — never committed. `.env.example` is committed as a template.
- Model string for `ChatAnthropic`: `"claude-sonnet-5"`.
- Reuse `src/data_loading.py`'s `load_companies()` and `config.py`'s path constants — do not duplicate parquet-loading logic.

---

## File Structure

```
requirements.txt                          # + langgraph, langchain-anthropic, anthropic, streamlit, python-dotenv, pytest
.env.example                                  # ANTHROPIC_API_KEY=sk-ant-... template
.gitignore                                       # + .env
src/task2_credit_agent/
  __init__.py
  guardrail.py                                       # check_guardrail(row) -> tuple[bool, str]
  tools.py                                            # 4 LangChain @tool functions + TOOLS list
  agent.py                                            # LangGraph graph + run_assessment(company_id) -> dict
  demo.py                                             # picks 3 profiles, runs agent, prints full trace
  streamlit_app.py                                    # Streamlit UI
tests/task2_credit_agent/
  __init__.py
  test_guardrail.py
  test_tools.py
  test_peer_benchmark.py
reports/task2_mini_report.md                  # written last, after demo output exists to reference
```

---

### Task 1: Environment setup — dependencies, API key scaffolding

**Files:**
- Modify: `requirements.txt`
- Create: `.env.example`
- Modify: `.gitignore`

**Interfaces:**
- Produces: working imports for `langgraph`, `langchain_anthropic`, `anthropic`, `streamlit`, `dotenv`, `pytest` in `.venv`.

- [ ] **Step 1: Add new dependencies to `requirements.txt`**

Append to `/Users/rahul/Documents/Project/liquidity/requirements.txt`:

```
langgraph>=0.2
langchain-anthropic>=0.3
anthropic>=0.40
streamlit>=1.38
python-dotenv>=1.0
pytest>=8.0
```

- [ ] **Step 2: Install and verify imports**

Run: `source .venv/bin/activate && pip install -r requirements.txt && python3 -c "import langgraph, langchain_anthropic, anthropic, streamlit, dotenv, pytest; print('ok')"`
Expected: `ok` printed, no import errors.

- [ ] **Step 3: Create `.env.example`**

Write to `/Users/rahul/Documents/Project/liquidity/.env.example`:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

- [ ] **Step 4: Gitignore `.env`**

Edit `/Users/rahul/Documents/Project/liquidity/.gitignore`, add under the existing entries:

```
# local secrets
.env
```

- [ ] **Step 5: Verify `.env` is actually ignored**

Run: `touch .env && git check-ignore .env && rm .env`
Expected: prints `.env` (confirms it's ignored), then the test file is removed.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .env.example .gitignore
git commit -m "chore: add Task 2 credit agent dependencies and API key scaffolding"
```

---

### Task 2: Guardrail — hard financial override rule

**Files:**
- Create: `src/task2_credit_agent/__init__.py`
- Create: `src/task2_credit_agent/guardrail.py`
- Test: `tests/task2_credit_agent/__init__.py`
- Test: `tests/task2_credit_agent/test_guardrail.py`

**Interfaces:**
- Produces: `check_guardrail(row: pd.Series) -> tuple[bool, str]` — `(fired, reason)`. `reason` is `""` when not fired. Consumed by `tools.py` (Task 3) and `agent.py` (Task 5).

- [ ] **Step 1: Create package `__init__.py` files**

Write empty file `/Users/rahul/Documents/Project/liquidity/src/task2_credit_agent/__init__.py`.
Write empty file `/Users/rahul/Documents/Project/liquidity/tests/task2_credit_agent/__init__.py`.

- [ ] **Step 2: Write the failing tests**

Write to `/Users/rahul/Documents/Project/liquidity/tests/task2_credit_agent/test_guardrail.py`:

```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `source .venv/bin/activate && pytest tests/task2_credit_agent/test_guardrail.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.task2_credit_agent.guardrail'`

- [ ] **Step 4: Write the implementation**

Write to `/Users/rahul/Documents/Project/liquidity/src/task2_credit_agent/guardrail.py`:

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `source .venv/bin/activate && pytest tests/task2_credit_agent/test_guardrail.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add src/task2_credit_agent/__init__.py src/task2_credit_agent/guardrail.py tests/task2_credit_agent/__init__.py tests/task2_credit_agent/test_guardrail.py
git commit -m "feat: add Task 2 hard financial guardrail (CompanyStatus == Out of Business)"
```

---

### Task 3: Tools — financial snapshot and engagement metrics

**Files:**
- Create: `src/task2_credit_agent/tools.py`
- Test: `tests/task2_credit_agent/test_tools.py`

**Interfaces:**
- Consumes: `check_guardrail(row) -> tuple[bool, str]` from Task 2 (`src/task2_credit_agent/guardrail.py`); `load_companies() -> pd.DataFrame` from `src/data_loading.py`.
- Produces: `get_financial_snapshot`, `get_engagement_metrics`, `check_guardrail_status` — LangChain `@tool`-decorated functions taking `company_id: str`, invoked in tests via `.invoke({"company_id": ...})`. Also produces module-level `_companies()` (cached loader) and `_get_row(company_id)` helpers, reused by Task 4's `compute_peer_benchmark`.

- [ ] **Step 1: Write the failing tests**

Write to `/Users/rahul/Documents/Project/liquidity/tests/task2_credit_agent/test_tools.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source .venv/bin/activate && pytest tests/task2_credit_agent/test_tools.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.task2_credit_agent.tools'`

- [ ] **Step 3: Write the implementation**

Write to `/Users/rahul/Documents/Project/liquidity/src/task2_credit_agent/tools.py`:

```python
import pandas as pd
from langchain_core.tools import tool

from src.data_loading import load_companies
from src.task2_credit_agent.guardrail import check_guardrail

_companies_cache: pd.DataFrame | None = None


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
        "sales_main_product": int(row["SalesOfMainProduct"]),
        "sales_other_product": int(row["SalesOfOtherProduct"]),
        "monthly_budget": None if pd.isna(row["Monthly budget"]) else float(row["Monthly budget"]),
        "investments": int(row["Investments"]),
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
        "todays_clients": int(row["TodaysClients"]),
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `source .venv/bin/activate && pytest tests/task2_credit_agent/test_tools.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add src/task2_credit_agent/tools.py tests/task2_credit_agent/test_tools.py
git commit -m "feat: add financial snapshot and engagement metrics tools for Task 2 agent"
```

---

### Task 4: Tool — peer benchmark

**Files:**
- Modify: `src/task2_credit_agent/tools.py`
- Test: `tests/task2_credit_agent/test_peer_benchmark.py`

**Interfaces:**
- Consumes: `_companies()`, `_get_row(company_id)` from Task 3 (same file, already defined).
- Produces: `compute_peer_benchmark` tool, and the module-level `TOOLS` list (all 4 tools) consumed by `agent.py` in Task 5.

- [ ] **Step 1: Write the failing tests**

Write to `/Users/rahul/Documents/Project/liquidity/tests/task2_credit_agent/test_peer_benchmark.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source .venv/bin/activate && pytest tests/task2_credit_agent/test_peer_benchmark.py -v`
Expected: FAIL with `AttributeError: module 'src.task2_credit_agent.tools' has no attribute 'compute_peer_benchmark'`

- [ ] **Step 3: Add the implementation**

Append to `/Users/rahul/Documents/Project/liquidity/src/task2_credit_agent/tools.py` (after `check_guardrail_status`, before nothing else exists yet):

```python
@tool
def compute_peer_benchmark(company_id: str) -> dict:
    """Compare a company's key financial/engagement metrics against the median and percentile of same-PrimaryType peers."""
    row = _get_row(company_id)
    df = _companies()
    peer_group = df[df["PrimaryType"] == row["PrimaryType"]]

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
        "peer_group_size": int(len(peer_group)),
        "total_sales": {
            "value": float(total_sales),
            "peer_median": float(peer_sales.median()) if len(peer_sales) > 0 else None,
            "percentile": sales_percentile,
        },
        "investments": _percentile("Investments"),
        "total_active_clients": _percentile("TotalActiveClients"),
    }


TOOLS = [get_financial_snapshot, get_engagement_metrics, compute_peer_benchmark, check_guardrail_status]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `source .venv/bin/activate && pytest tests/task2_credit_agent/ -v`
Expected: 15 passed (4 guardrail + 7 tools + 4 peer benchmark).

- [ ] **Step 5: Commit**

```bash
git add src/task2_credit_agent/tools.py tests/task2_credit_agent/test_peer_benchmark.py
git commit -m "feat: add peer benchmark tool, complete Task 2 tool set"
```

---

### Task 5: LangGraph agent — reasoning loop + structural guardrail override

**Files:**
- Create: `src/task2_credit_agent/agent.py`

**Interfaces:**
- Consumes: `TOOLS` from `src/task2_credit_agent/tools.py` (Task 4); `check_guardrail` from `src/task2_credit_agent/guardrail.py` (Task 2); `load_companies()` from `src/data_loading.py`.
- Produces: `run_assessment(company_id: str) -> dict` — returns the final LangGraph state dict, with `state["assessment"]` containing `{"recommendation": str, "confidence": str, "rationale": str, "guardrail_fired": bool, "guardrail_reason": str | None}` and `state["messages"]` containing the full reasoning trace (all `AIMessage`/`ToolMessage` objects). Consumed by `demo.py` (Task 6) and `streamlit_app.py` (Task 7).

This task has no automated tests — it requires a live `ANTHROPIC_API_KEY` and produces non-deterministic LLM output, so it's verified by manual run-and-inspect (Step 3 below), not pytest. Requires `.env` to exist locally with a real key (see Task 1's `.env.example` — the developer running this plan must have created their own `.env` by now, per the plan's Global Constraints).

- [ ] **Step 1: Write `agent.py`**

Write to `/Users/rahul/Documents/Project/liquidity/src/task2_credit_agent/agent.py`:

```python
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.data_loading import load_companies
from src.task2_credit_agent.guardrail import check_guardrail
from src.task2_credit_agent.tools import TOOLS

load_dotenv()

SUBMIT_ASSESSMENT_TOOL = {
    "name": "submit_assessment",
    "description": "Submit the final credit assessment for this company. Call this exactly once, after you've gathered enough signal from the other tools.",
    "input_schema": {
        "type": "object",
        "properties": {
            "recommendation": {"type": "string", "enum": ["Continue", "Review", "No-Go"]},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "rationale": {
                "type": "string",
                "description": "Natural-language summary of the key factors driving this recommendation.",
            },
        },
        "required": ["recommendation", "confidence", "rationale"],
    },
}

SYSTEM_PROMPT = """You are a credit analyst assistant. Given a company_id, use the \
available tools to gather financial, engagement, and peer-benchmark signals, then \
decide whether to recommend Continue, Review, or No-Go for a growth-capital \
application. Call check_guardrail_status early to see if a hard rule already \
applies to this company. Always end by calling submit_assessment exactly once \
with your recommendation, confidence, and rationale."""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    company_id: str
    assessment: dict | None


def build_agent():
    model = ChatAnthropic(model="claude-sonnet-5", temperature=0)
    model_with_tools = model.bind_tools(TOOLS + [SUBMIT_ASSESSMENT_TOOL])

    def call_model(state: AgentState) -> dict:
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def route(state: AgentState) -> Literal["tools", "extract_assessment"]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return "extract_assessment"
        if any(tc["name"] == "submit_assessment" for tc in last.tool_calls):
            return "extract_assessment"
        return "tools"

    def extract_assessment(state: AgentState) -> dict:
        last = state["messages"][-1]
        assessment = None
        if isinstance(last, AIMessage):
            for tc in last.tool_calls:
                if tc["name"] == "submit_assessment":
                    assessment = dict(tc["args"])
        if assessment is None:
            assessment = {
                "recommendation": "Review",
                "confidence": "low",
                "rationale": "Agent did not submit a structured assessment before ending its turn.",
            }
        return {"assessment": assessment}

    def guardrail_node(state: AgentState) -> dict:
        companies = load_companies()
        row = companies[companies["CompanyID"] == state["company_id"]].iloc[0]
        fired, reason = check_guardrail(row)
        assessment = dict(state["assessment"])
        assessment["guardrail_fired"] = fired
        if fired:
            original_recommendation = assessment["recommendation"]
            original_rationale = assessment["rationale"]
            assessment["recommendation"] = "No-Go"
            assessment["confidence"] = "high"
            assessment["rationale"] = (
                f"GUARDRAIL OVERRIDE: {reason} "
                f"(Agent's own conclusion, now overridden, was: {original_recommendation} — {original_rationale})"
            )
            assessment["guardrail_reason"] = reason
        else:
            assessment["guardrail_reason"] = None
        return {"assessment": assessment}

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("extract_assessment", extract_assessment)
    graph.add_node("guardrail", guardrail_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "extract_assessment": "extract_assessment"})
    graph.add_edge("tools", "agent")
    graph.add_edge("extract_assessment", "guardrail")
    graph.add_edge("guardrail", END)

    return graph.compile()


def run_assessment(company_id: str) -> dict:
    app = build_agent()
    return app.invoke(
        {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Assess company_id={company_id} for a growth-capital credit decision."),
            ],
            "company_id": company_id,
            "assessment": None,
        }
    )
```

- [ ] **Step 2: Confirm `.env` has a real API key**

Run: `test -f .env && grep -q "ANTHROPIC_API_KEY=sk-ant-" .env && echo "key present"`
Expected: `key present`. If not, stop and get a key from console.anthropic.com → API Keys → Create Key, then write it to `.env` as `ANTHROPIC_API_KEY=sk-ant-...` before continuing.

- [ ] **Step 3: Manual smoke test — run on one real company**

Run:
```bash
source .venv/bin/activate && python3 -c "
import sys; sys.path.insert(0, '.')
from src.data_loading import load_companies
from src.task2_credit_agent.agent import run_assessment

company_id = load_companies()['CompanyID'].iloc[0]
result = run_assessment(company_id)
print('Assessment:', result['assessment'])
print('Message count:', len(result['messages']))
for m in result['messages']:
    print('---', type(m).__name__, '---')
    print(getattr(m, 'content', m))
"
```
Expected: no exceptions; `Assessment:` line shows a dict with `recommendation` in `{Continue, Review, No-Go}`, `confidence` in `{low, medium, high}`, non-empty `rationale`, and a `guardrail_fired` boolean; the message trace shows at least one tool call before the final `submit_assessment` call.

- [ ] **Step 4: Commit**

```bash
git add src/task2_credit_agent/agent.py
git commit -m "feat: add LangGraph credit assessment agent with structural guardrail override"
```

---

### Task 6: Demo — 3 company profiles with full reasoning traces

**Files:**
- Create: `src/task2_credit_agent/demo.py`

**Interfaces:**
- Consumes: `run_assessment(company_id: str) -> dict` from Task 5.
- Produces: console output demonstrating 3 profiles (Continue, agent-reasoned No-Go, guardrail-fired No-Go) with full reasoning traces — this output is what Task 8's mini report references.

- [ ] **Step 1: Write `demo.py`**

Write to `/Users/rahul/Documents/Project/liquidity/src/task2_credit_agent/demo.py`:

```python
"""Demonstrates the Task 2 credit assessment agent on 3 company profiles:
one clean Continue, one agent-reasoned No-Go, and one where the hard
guardrail overrides the agent regardless of its own conclusion. Run:

    python -m src.task2_credit_agent.demo
"""
import sys

from langchain_core.messages import AIMessage, ToolMessage

from src.data_loading import load_companies
from src.task2_credit_agent.agent import run_assessment


def pick_demo_companies() -> dict:
    df = load_companies()

    healthy = df[
        (df["CompanyStatus"] == "Actively Seeking New Employees")
        & ((df["SalesOfMainProduct"] + df["SalesOfOtherProduct"]) > 0)
        & (df["Investments"] > 0)
    ].sort_values("Investments", ascending=False)

    struggling = df[
        (df["CompanyStatus"] != "Out of Business")
        & (df["Investments"] == 0)
        & ((df["SalesOfMainProduct"] + df["SalesOfOtherProduct"]) == 0)
    ]

    guardrail_case = df[df["CompanyStatus"] == "Out of Business"]

    return {
        "Continue (expected)": healthy.iloc[0]["CompanyID"],
        "No-Go via agent reasoning (expected)": struggling.iloc[0]["CompanyID"],
        "Guardrail-fired No-Go (expected)": guardrail_case.iloc[0]["CompanyID"],
    }


def print_trace(company_id: str, label: str) -> None:
    print(f"\n{'=' * 80}\n{label}: {company_id}\n{'=' * 80}")
    result = run_assessment(company_id)

    for message in result["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                print(f"  [tool call] {call['name']}({call['args']})")
            if message.content:
                print(f"  [agent reasoning] {message.content}")
        elif isinstance(message, ToolMessage):
            print(f"  [tool result: {message.name}] {message.content}")

    assessment = result["assessment"]
    print(f"\n  Recommendation: {assessment['recommendation']}")
    print(f"  Confidence:     {assessment['confidence']}")
    print(f"  Guardrail fired: {assessment['guardrail_fired']}")
    print(f"  Rationale:      {assessment['rationale']}")


def main() -> None:
    companies = pick_demo_companies()
    for label, company_id in companies.items():
        print_trace(company_id, label)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the demo and manually verify**

Run: `source .venv/bin/activate && python3 -m src.task2_credit_agent.demo`
Expected: 3 sections print, each showing at least one `[tool call]` line before the final assessment. The "Guardrail-fired" section's `Guardrail fired:` line reads `True` and its `Recommendation:` reads `No-Go` regardless of what the agent's own reasoning concluded — confirm by eye that the rationale contains `GUARDRAIL OVERRIDE`. The other two sections show `Guardrail fired: False`.

- [ ] **Step 3: Commit**

```bash
git add src/task2_credit_agent/demo.py
git commit -m "feat: add Task 2 demo script covering 3 profiles including guardrail override"
```

---

### Task 7: Streamlit app

**Files:**
- Create: `src/task2_credit_agent/streamlit_app.py`

**Interfaces:**
- Consumes: `run_assessment(company_id: str) -> dict` from Task 5; `load_companies()` from `src/data_loading.py`.
- Produces: a runnable Streamlit page (no other module depends on this one).

No automated tests — verified by manually launching the app and clicking through, per Step 2.

- [ ] **Step 1: Write `streamlit_app.py`**

Write to `/Users/rahul/Documents/Project/liquidity/src/task2_credit_agent/streamlit_app.py`:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from src.data_loading import load_companies
from src.task2_credit_agent.agent import run_assessment

st.set_page_config(page_title="Credit Assessment Agent", layout="wide")
st.title("Credit Assessment Agent")

companies = load_companies()
company_id = st.selectbox("Select a company", sorted(companies["CompanyID"].unique()))

if st.button("Run Assessment"):
    with st.spinner("Agent reasoning..."):
        result = run_assessment(company_id)
    assessment = result["assessment"]

    if assessment["guardrail_fired"]:
        st.error(f"Guardrail fired: {assessment['guardrail_reason']}")

    col1, col2 = st.columns(2)
    col1.metric("Recommendation", assessment["recommendation"])
    col2.metric("Confidence", assessment["confidence"])
    st.subheader("Rationale")
    st.write(assessment["rationale"])

    st.subheader("Key signals considered")
    for message in result["messages"]:
        if isinstance(message, ToolMessage) and message.name != "submit_assessment":
            with st.expander(f"Tool: {message.name}"):
                st.json(message.content)

    with st.expander("Full reasoning trace"):
        for message in result["messages"]:
            if isinstance(message, AIMessage):
                if message.tool_calls:
                    for call in message.tool_calls:
                        st.write(f"**Tool call:** `{call['name']}({call['args']})`")
                if message.content:
                    st.write(f"**Agent:** {message.content}")
            elif isinstance(message, ToolMessage):
                st.write(f"**Tool result ({message.name}):** {message.content}")
```

- [ ] **Step 2: Launch and manually verify**

Run: `source .venv/bin/activate && streamlit run src/task2_credit_agent/streamlit_app.py`
Expected: browser opens; select a `CompanyID` from the dropdown, click "Run Assessment", confirm the recommendation/confidence/rationale render, the "Key signals considered" section shows expandable tool outputs, and the "Full reasoning trace" expander shows the tool-call sequence. Then pick a company with `CompanyStatus == "Out of Business"` (cross-reference via `python3 -c "from src.data_loading import load_companies; print(load_companies()[load_companies()['CompanyStatus']=='Out of Business']['CompanyID'].iloc[0])"`) and confirm the red guardrail banner appears with recommendation `No-Go`. Stop the server (Ctrl+C) after verifying.

- [ ] **Step 3: Commit**

```bash
git add src/task2_credit_agent/streamlit_app.py
git commit -m "feat: add Streamlit app for Task 2 credit assessment agent"
```

---

### Task 8: Mini report

**Files:**
- Create: `reports/task2_mini_report.md`

**Interfaces:**
- Consumes: actual output observed from Task 6's demo run (paste real recommendation/confidence/rationale values, not placeholders) and the guardrail rationale from Task 2.

- [ ] **Step 1: Write the mini report**

Write to `/Users/rahul/Documents/Project/liquidity/reports/task2_mini_report.md`, filling in the `<...>` markers with the actual values printed by `python -m src.task2_credit_agent.demo` in Task 6 — do not leave them as placeholders:

```markdown
# Task 2 Mini Report — Credit Assessment Agent

*Run the agent: `python -m src.task2_credit_agent.demo`. Streamlit app: `streamlit run src/task2_credit_agent/streamlit_app.py`.*

## Approach and key assumptions

- Built on LangGraph + Claude (`claude-sonnet-5`): an `agent` node runs a standard ReAct tool-calling loop over 4 tools (financial snapshot, engagement metrics, peer benchmark, guardrail status), terminating by calling a structured `submit_assessment` tool rather than free-text output.
- The hard guardrail (`CompanyStatus == "Out of Business"` → forced `No-Go`) is enforced in a separate graph node that runs unconditionally after the agent and reads the company's raw status directly — not a prompted convention the LLM could ignore. This was a deliberate choice: prompting the agent to "always respect the guardrail tool" would not satisfy the assignment's "overrides the LLM's recommendation regardless of its output" requirement, since an LLM can still contradict a tool result in its final text.
- Tools were built fresh from `Companies.parquet`'s raw fields rather than reusing Task 1's landlord-specific `success_score` — the two tasks ask genuinely different questions (tenant success for a landlord vs. credit-worthiness for growth capital).
- Peer benchmarking groups by `PrimaryType` (the same field found in Task 1 to be an investor/funding taxonomy rather than a retail business type — e.g. "Angel Group", "VC-Backed Company") — arguably a better fit for Task 2's growth-capital framing than it was for Task 1's landlord framing.

## What the analysis revealed

- Demonstrated on 3 profiles:
  - **Continue case** (`<company_id from demo output>`): recommendation `<recommendation>`, confidence `<confidence>`. Rationale: "<rationale text from demo output>"
  - **Agent-reasoned No-Go case** (`<company_id>`): recommendation `<recommendation>`, confidence `<confidence>`, guardrail did not fire. Rationale: "<rationale text>"
  - **Guardrail-fired case** (`<company_id>`): agent's own conclusion before override was `<original recommendation from rationale text>`; guardrail forced it to `No-Go`/`high` confidence regardless.
- The guardrail fires on 364 of 26,981 companies (1.3%) with `CompanyStatus == "Out of Business"` — rare enough not to trivialize the agent's reasoning, common enough to demonstrate reliably.

### Guardrail threshold rationale

`CompanyStatus == "Out of Business"` was chosen over alternatives (e.g. zero sales + zero investments) because it's a direct, unambiguous business-health fact rather than an inferred signal — a company that no longer operates cannot sensibly receive growth capital on any reading of "financial guardrail," and it doesn't require picking an arbitrary numeric threshold that a case-by-case reviewer might disagree with.

### Evaluating agent quality at scale

Run the agent across a large sample of `Companies.parquet` rows and compare its `recommendation` distribution against an independent signal not used by the agent's tools — e.g., a held-out slice of Task 1's derived company `success_label` (used only for evaluation here, never as an agent input) — checking whether `No-Go`/`Review` recommendations skew toward companies that Task 1's independent analysis also flagged as low-success. Track agreement rate over time as a scalar metric, and have a human credit analyst spot-check a random sample of `Review` and `No-Go` cases (the ones with the most business risk if wrong) rather than every case.

### Production monitoring for drift

Track: the recommendation-distribution mix over time (a sudden shift toward `No-Go` or `Continue` without a corresponding shift in the input data is a red flag); the guardrail fire-rate (should track the underlying `Out of Business` rate in the incoming data — a mismatch suggests a data pipeline issue upstream, not an agent issue); confidence-level distribution (an agent that becomes uniformly "high confidence" over time may be miscalibrated); rationale length/specificity (a collapse into generic boilerplate rationale text is a sign of degraded reasoning); and tool-call failure/timeout rates.

## What I'd improve given more time

- Add a second guardrail candidate (e.g., zero revenue *and* zero investments) and compare how often it fires alongside/independently of the `Out of Business` rule, to check whether one hard rule is enough coverage in practice.
- Replace the manual `pick_demo_companies()` heuristics in `demo.py` with a stratified sample across `PrimaryType` so the 3 demo profiles are more representative of the full peer-group diversity the benchmarking tool relies on.
- Add response caching or a cheaper triage pass (e.g., only invoke the full agent for companies that fail a fast pre-filter) to control cost if this were run across the full ~27K company table rather than 3 demo profiles.
```

- [ ] **Step 2: Verify no placeholder markers remain**

Run: `grep -n '<' reports/task2_mini_report.md`
Expected: no output (all `<...>` markers replaced with real values from the demo run).

- [ ] **Step 3: Commit**

```bash
git add reports/task2_mini_report.md
git commit -m "docs: add Task 2 mini report"
```
