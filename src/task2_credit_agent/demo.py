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
        & (df["Investments"] == 1)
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
