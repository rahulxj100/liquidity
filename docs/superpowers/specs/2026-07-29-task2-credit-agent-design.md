# Task 2 — Credit Assessment Agent — Design

## Context

Assignment Task 2 (`DS_Assignment.md`): build an LLM-powered agent that accepts a company profile and produces a structured recommendation (`Continue`/`Review`/`No-Go`), a confidence level (`low`/`medium`/`high`), and a natural-language rationale. The agent must use a tool-calling pattern with at least 3 tools, enforce at least one hard financial guardrail that overrides the LLM regardless of its own output, be demonstrated on at least 3 company profiles (including one where the guardrail fires), show its reasoning steps (not just final output), and be presented through a Streamlit app. Data: `Companies.parquet` — same file already characterized in depth during Task 1 (schema, null rates, categorical cardinality all known from that work).

This is a different question from Task 1: Task 1 scored whether a landlord is good for *tenant* success; Task 2 assesses whether a *company* is credit-worthy for growth capital. Task 1's derived `success_score` is not reused as an input here — conflating the two would blur two genuinely different labels. Tools are built fresh from raw `Companies.parquet` fields.

## Architecture

LangGraph state graph with Anthropic Claude as the LLM:

```
START → agent node (ReAct-style tool-calling loop) → guardrail node (deterministic) → END
```

- **Agent node**: LLM reasons over the company profile, calls tools as needed, and must terminate by calling a `submit_assessment` tool (structured schema: `recommendation` enum of `Continue`/`Review`/`No-Go`, `confidence` enum of `low`/`medium`/`high`, `rationale` string) — this is the standard LangGraph pattern for reliable structured final output instead of parsing free text.
- **Guardrail node**: pure Python, runs unconditionally after the agent node, reads the company's raw `CompanyStatus` directly from `Companies.parquet` (not from anything the agent said or did), and overrides the recommendation/confidence/rationale if the rule fires.

This was chosen over two alternatives considered and rejected:
- **Guardrail as a "mandatory first tool"** (prompt the LLM to always check it and respect it) — rejected because it isn't a *hard* override; an LLM can still contradict a tool result in its final answer, which fails the assignment's explicit "overrides the LLM's recommendation regardless of its output" requirement.
- **Pre-filtering before the LLM runs** (skip the agent entirely if the rule fires, return a canned response) — rejected because it loses the reasoning trace on exactly the demo case that most needs one; the assignment wants reasoning steps shown even for the guardrail-fired example.

## Guardrail

`CompanyStatus == "Out of Business"` → forced `No-Go`, confidence `high`, rationale replaced with a rule-based explanation ("Company status is Out of Business — growth capital cannot be extended to a non-operating business regardless of other signals").

Rationale for this specific rule: it's a direct, unambiguous business-health fact (not an inferred/derived signal), it's genuinely disqualifying for a growth-capital decision on its face, and it's demonstrable — 364 of 26,981 companies (1.3%) carry this status, giving a real example for the required guardrail-fired demo case, without being so common that it trivializes the rest of the agent's reasoning.

## Tools (4)

All operate on a single `company_id` against `Companies.parquet`:

1. **`get_financial_snapshot`** — `SalesOfMainProduct`, `SalesOfOtherProduct`, `Monthly budget`, `Investments`, `YearFounded`, `CompanyStatus`, `Rank`.
2. **`get_engagement_metrics`** — `TodaysClients`, `ReturningClient`, `TotalActiveClients`, a computed retention rate, plus the windowed client/visitor fields (`ClientsInTheLastNDays/Months`, `TotalClientsInTheLastNDays/Months`) where present — these are 47-98% null per Task 1's EDA, so the tool explicitly reports "insufficient data" for a window rather than silently returning null or a misleading zero.
3. **`compute_peer_benchmark`** — the company's key metrics (sales, retention, investments) expressed as percentile/median position within same-`PrimaryType` peers, giving relative context an analyst would want ("this company's sales sit in the 80th percentile of its peer group").
4. **`check_guardrail_status`** — exposes the hard rule as a tool the agent can call and reason about explicitly. This is *not* the enforcement mechanism (the guardrail node is) — it's there so the agent's own reasoning trace can reference the guardrail rather than being surprised by an override it never saw coming.

## Demo (≥3 profiles)

`demo.py` selects 3 `CompanyID`s programmatically:
- One clean `Continue` case (healthy financials, active status, no guardrail involvement).
- One clean `No-Go` case the agent reaches through its own reasoning (poor signals, but `CompanyStatus` isn't "Out of Business" — guardrail doesn't fire).
- One guardrail-fired case: `CompanyStatus == "Out of Business"`, agent reasons normally over whatever signals exist, guardrail node overrides the final output regardless.

Full reasoning trace printed for all 3 — tool calls with arguments/results, the agent's intermediate reasoning text, and the final (possibly overridden) structured output.

## Streamlit app

`streamlit_app.py`: searchable dropdown to select a `CompanyID`, a "Run Assessment" button, then displays: recommendation badge, confidence, rationale, the raw signal values the tools returned (financial snapshot / engagement metrics / peer benchmark), and an expandable "reasoning steps" panel showing the full tool-call trace. If the guardrail fired, a visible banner states so and explains why, distinct from the agent's own rationale.

## File layout

```
src/task2_credit_agent/
  tools.py             # the 4 tool functions
  guardrail.py           # the hard rule as a pure function
  agent.py                 # LangGraph graph: agent node, tool node, guardrail node, submit_assessment schema
  demo.py                    # runs the 3-profile demo, prints full reasoning traces
  streamlit_app.py            # the UI
.env.example                       # ANTHROPIC_API_KEY=... template, not committed with a real key
```

New dependencies added to `requirements.txt`: `langgraph`, `langchain-anthropic`, `anthropic`, `streamlit`, `python-dotenv`.

## API key setup

Get a key at console.anthropic.com → API Keys → Create Key. Store it in a local `.env` file (gitignored) as `ANTHROPIC_API_KEY=sk-ant-...`, loaded via `python-dotenv` at process startup in `agent.py`/`streamlit_app.py`. `.env.example` is committed as a template with no real key, documenting the expected variable name.

## Mini report (per assignment's explicit questions for this task)

To be written after the agent is built and demonstrated, addressing:
- How the guardrail was chosen and its threshold (the "Out of Business" rationale above).
- How to evaluate whether the agent makes good decisions at scale (e.g., comparing agent recommendations against Task 1-style derived outcome labels on a held-out sample, human-analyst spot-checking, agreement-rate tracking over time).
- What to monitor in production for drift/untrustworthiness (e.g., recommendation-distribution shift, confidence-calibration drift, guardrail-fire-rate changes, rationale-length/quality degradation, tool-call failure rates).

## Verification

- Run `demo.py` and manually inspect that all 3 reasoning traces are coherent, the guardrail-fired case is clearly overridden regardless of the agent's own conclusion, and structured output validates against the `submit_assessment` schema every time.
- Launch `streamlit_app.py` locally and exercise the golden path (select a company, run assessment, see all expected fields) plus the guardrail-fired path in the browser.
- Confirm `.env.example` exists and no real API key is ever committed (check `.gitignore` covers `.env`).
