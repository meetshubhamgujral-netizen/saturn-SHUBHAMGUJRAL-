"""AI Data Chat: dataset-grounded Q&A using the deterministic chat engine."""
from __future__ import annotations

import streamlit as st

from utils import chat
from utils.theme import hero, init_state, inject_theme, require_data

st.set_page_config(page_title="Data Chat · Saturn", page_icon="💬", layout="wide")
inject_theme()
init_state()
hero("AI Data Chat", "Ask questions answered strictly from your uploaded dataset.")

if not require_data():
    st.stop()

df = st.session_state["df"]

st.caption(
    "This assistant is grounded in your data only — it never uses outside knowledge "
    "and needs no API key. Try the examples below."
)
examples = [
    "Summarise the data",
    "Which group has the highest value?",
    "Compare a metric across a category",
    "Correlation between two numeric columns",
    "Bar chart of a column",
]
ex_cols = st.columns(len(examples))
for c, e in zip(ex_cols, examples):
    if c.button(e, use_container_width=True):
        st.session_state["chat_history"].append(("user", e))
        ans = chat.answer_question(df, e)
        st.session_state["chat_history"].append(("assistant", ans))

prompt = st.chat_input("Ask about your dataset…")
if prompt:
    st.session_state["chat_history"].append(("user", prompt))
    ans = chat.answer_question(df, prompt)
    st.session_state["chat_history"].append(("assistant", ans))

for role, payload in st.session_state["chat_history"]:
    with st.chat_message(role):
        if role == "user":
            st.write(payload)
        else:
            st.write(payload["text"])
            if payload.get("table") is not None:
                st.dataframe(payload["table"], use_container_width=True)
            if payload.get("figure") is not None:
                st.plotly_chart(payload["figure"], use_container_width=True)

if st.session_state["chat_history"]:
    if st.button("🧹 Clear conversation"):
        st.session_state["chat_history"] = []
        st.rerun()
