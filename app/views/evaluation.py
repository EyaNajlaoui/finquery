"""Evaluation: the measured results in plain language (all the details are in the README)."""
from __future__ import annotations

import pandas as pd
import streamlit as st
import ui

README_URL = "https://github.com/EyaNajlaoui/finquery#results"

ui.setup_page()
st.title("Evaluation")
st.caption("How often FinQuery is right, measured on questions written by financial analysts "
           "(FinanceBench, a public benchmark).")

# --- answers: the two modes of the app, same questions and same model --------------------------
st.subheader("Answers", divider="gray")
agent = ui.load_json("generation_dev_agent_corpus_gpt-oss-20b.json")
fast = ui.load_json("generation_dev_window_corpus_gpt-oss-20b.json")
if agent and fast:
    n = agent["questions"]
    st.markdown(f"On the same {n} questions, **Agent mode answers {agent['correct'] * n:.0f} correctly**, "
                f"against {fast['correct'] * n:.0f} for Fast mode. It takes longer because it searches "
                "several times and uses a calculator.")
    st.dataframe(pd.DataFrame([{
        "Mode": name, "Correct answers": f"{s['correct'] * n:.0f} of {n}",
        "Cites the expected page": f"{s['cites_evidence_page'] * n:.0f} of {n}",
        "Says it cannot answer": f"{s['refusals'] * n:.0f} of {n}",
        "Average time": f"{s['avg_seconds']:.0f} s"} for name, s in (("Agent", agent), ("Fast", fast))]),
        hide_index=True, width="stretch")
else:
    st.info("No results yet.")

# --- search: development and test questions side by side -----------------------------------------
st.subheader("Finding the right page", divider="gray")
dev, test = ui.load_json("retrieval_dev.json"), ui.load_json("retrieval_test.json")
if dev and test:
    methods = {"Search by meaning": "corpus/dense", "Search by keywords": "corpus/bm25",
               "Both combined": "corpus/hybrid",
               "Combined + re-ranked (used by FinQuery)": "corpus/hybrid_rerank"}
    st.markdown("How often the page holding the answer is among the first 4 results, "
                "searching all 18 sample filings.")
    st.dataframe(pd.DataFrame([{
        "Search method": label,
        "Questions used to tune FinQuery (20)": round(dev["summary"][key]["recall@4"], 2),
        "New questions (30)": round(test["summary"][key]["recall@4"], 2)} for label, key in methods.items()]),
        hide_index=True, width="stretch", column_config={
            c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
            for c in ("Questions used to tune FinQuery (20)", "New questions (30)")})
    st.markdown("The method used by FinQuery was the best on the first 20 questions, but **this was not "
                "confirmed on the 30 new ones**, where the simpler search by meaning does better.")
else:
    st.info("No results yet.")

st.link_button("Full method and results", README_URL, icon=":material/open_in_new:")
