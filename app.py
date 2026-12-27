import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer, load_data

with open("outputs/rag_choice.json") as f:
    CHOICE = json.load(f)


@st.cache_resource
def get_store(strategy):
    articles, _ = load_data()
    return Store(articles, strategy)


st.title("Airtel Care Desk")
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked (" + decision + ")"
    else:
        reply = answer(get_store(CHOICE["strategy"]), question, CHOICE["k"], CHOICE["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "no answer"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in st.session_state.history:
    st.sidebar.markdown(item["question"] + " : " + item["outcome"])
    st.sidebar.divider()
