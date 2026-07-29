from typing import Annotated, Literal, Optional, TypedDict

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
    assessment: Optional[dict]


def build_agent():
    model = ChatAnthropic(model="claude-sonnet-5", max_tokens=4096)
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
