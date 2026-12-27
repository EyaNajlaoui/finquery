"""Documents: the visitor's uploads and the sample library."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st
import ui

from finquery.config import get_settings
from finquery.ingestion.chunker import doc_type_label

ui.setup_page()
st.title("Documents")
settings = get_settings()
all_docs = ui.catalog()
docs = [d for d in all_docs if d["source"] == "library"]
uploads = [d for d in all_docs if d["source"] == "upload"]


def time_left(added_at: float) -> str:
    """'Deleted in about 1 h 40 min' (a delay, so the visitor's time zone does not matter)."""
    minutes = int((added_at + settings["uploads"].get("max_age_hours", 2) * 3600 - time.time()) / 60)
    if minutes < 1:
        return "Expired, about to be deleted"
    hours, rest = divmod(minutes, 60)
    return "Deleted in about " + " ".join(p for p in (f"{hours} h" if hours else "",
                                                      f"{rest} min" if rest else "") if p)


st.subheader("Your documents", divider="gray")
if not uploads:
    st.markdown("You have not added a document yet.")
    if st.button("Add a document", icon=":material/upload_file:", type="primary"):
        st.switch_page("views/chat.py")
for d in uploads:
    c1, c2, c3 = st.columns([5, 3, 1], vertical_alignment="center")
    c1.markdown(f"**{ui.doc_label(d).removeprefix('📄 ')}**  \n"
                f"<span class='fq-meta'>{ui.html.escape(d['filename'])}</span>", unsafe_allow_html=True)
    c2.markdown(f"<span class='fq-meta'>{d['pages']} pages<br>{time_left(d.get('added_at', 0))}</span>",
                unsafe_allow_html=True)
    if c3.button("", icon=":material/delete:", key=f"rm_{d['doc_name']}", help="Remove this document"):
        ui.get_system().remove(d["doc_name"], owner=ui.owner())
        st.rerun()

st.subheader("Sample library", divider="gray")
if docs:
    table = pd.DataFrame([{"Company": d["company"], "Document": doc_type_label(d["doc_type"]),
                           "Fiscal year": str(d["doc_period"]), "Pages": ui.page_count(d["doc_name"])}
                          for d in docs])
    st.markdown(f"{len(docs)} public filings from {table['Company'].nunique()} companies "
                f"({table['Pages'].sum():,} pages), ready to be questioned.")
    st.dataframe(table.sort_values(["Company", "Fiscal year"]), hide_index=True, width="stretch",
                 height=36 * (len(table) + 1) + 3)
    st.caption("Source: FinanceBench (Patronus AI), CC BY-NC 4.0.")
else:
    st.info("The sample library is not available.")
