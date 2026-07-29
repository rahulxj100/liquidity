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
