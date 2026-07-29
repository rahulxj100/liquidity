# Task 2 Mini Report — Credit Assessment Agent

*Run the agent: `python -m src.task2_credit_agent.demo`. Streamlit app: `streamlit run src/task2_credit_agent/streamlit_app.py`.*

## Approach and key assumptions

- Built on LangGraph + Claude (`claude-sonnet-5`): an `agent` node runs a standard ReAct tool-calling loop over 4 tools (financial snapshot, engagement metrics, peer benchmark, guardrail status), terminating by calling a structured `submit_assessment` tool rather than free-text output.
- The hard guardrail (`CompanyStatus == "Out of Business"` → forced `No-Go`) is enforced in a separate graph node that runs unconditionally after the agent and reads the company's raw status directly — not a prompted convention the LLM could ignore. This was a deliberate choice: prompting the agent to "always respect the guardrail tool" would not satisfy the assignment's "overrides the LLM's recommendation regardless of its output" requirement, since an LLM can still contradict a tool result in its final text.
- Tools were built fresh from `Companies.parquet`'s raw fields rather than reusing Task 1's landlord-specific `success_score` — the two tasks ask genuinely different questions (tenant success for a landlord vs. credit-worthiness for growth capital).
- Peer benchmarking groups by `PrimaryType` (the same field found in Task 1 to be an investor/funding taxonomy rather than a retail business type — e.g. "Angel Group", "VC-Backed Company") — arguably a better fit for Task 2's growth-capital framing than it was for Task 1's landlord framing.

## What the analysis revealed

- Demonstrated on 3 profiles:
  - **Continue case** (`COMPANY_10337`): recommendation `Continue`, confidence `medium`. Rationale: "No guardrail triggered. Company shows exceptional financial strength relative to peers: total sales (287) and investments (632) both rank at ~100th percentile vs. Toys-sector peer median of 1, and total active clients (2,163) also rank at ~100th percentile vs. peer median of 14 — indicating significant scale advantage in its segment. Company has 13 years of operating history and an actively growing hiring posture. Retention rate (24.5%) is moderate but not alarming. Confidence is medium rather than high because several recency-windowed engagement fields (last 7 days/6 months clients and visitors) are null or very sparse due to acknowledged data-quality gaps, limiting visibility into near-term momentum. Overall, strong peer-relative fundamentals with no guardrail concerns support a Continue recommendation, though the engagement data gaps warrant monitoring."
  - **Agent-reasoned No-Go case** (`COMPANY_0001`): recommendation `No-Go`, confidence `medium`, guardrail did not fire. Rationale: "No hard guardrail triggered, but core fundamentals are weak: reported sales (main and other product) are both zero, investments are minimal (1 unit), and the company sits at the 0th percentile among 933 'Toys' peers on both sales and investments. Retention rate is very low (10%), with only 1 returning client out of 10 active clients, and total active clients (10) trail the peer median (14), landing at just the 40th percentile. While several windowed engagement fields (7-day/6-month/12-month clients and visitors) are null due to data-quality gaps and reduce certainty somewhat, the available core financial and retention signals are consistently poor and align with each other, pointing toward high credit risk for a growth-capital ask. This does not meet the bar for Continue, and given the severity/consistency of the negative signals (not just borderline metrics), a No-Go is more appropriate than a Review, though confidence is capped at medium due to the missing windowed engagement data."
  - **Guardrail-fired case** (`COMPANY_0093`): agent's own conclusion before override was `No-Go`; guardrail forced it to `No-Go`/`high` confidence regardless. The agent had independently reached No-Go on the merits (`CompanyStatus == "Out of Business"`, sales_main_product 0, retention rate 5%), but the guardrail node overwrote the final rationale to: "GUARDRAIL OVERRIDE: CompanyStatus is 'Out of Business' — growth capital cannot be extended to a non-operating business." — with the agent's own pre-override conclusion preserved parenthetically in the final rationale string, confirming the override composes with agent reasoning rather than merely suppressing it.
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
