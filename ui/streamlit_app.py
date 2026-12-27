"""Streamlit UI: streamlit run ui/streamlit_app.py  (pip install streamlit)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import streamlit as st
from app.graph import ask

st.set_page_config(page_title="Analytical Copilot", layout="wide")
st.title("Multi-Hybrid RAG + Text-to-SQL Analytical Copilot")
st.caption("Documents answer WHY - SQL answers HOW MUCH - every answer is grounded.")
q = st.text_input("Ask a finance question",
    "Why did Lending weaken in Q3 2025, and how much revenue did Lending make in Casablanca in Q3 2025?")
if st.button("Ask") and q:
    r = ask(q)
    c1, c2, c3 = st.columns(3)
    c1.metric("Route", r["route"]); c2.metric("Confidence", r["confidence"])
    c3.metric("Latency (ms)", r["latency_ms"])
    st.write(r["answer"])
    if r.get("sql"):
        st.subheader("Generated SQL"); st.code(r["sql"], language="sql")
        rows = (r.get("sql_result") or {}).get("rows", [])
        if rows:
            st.dataframe(rows)
            if len(rows) > 1 and len(rows[0]) == 2:
                k = list(rows[0]); st.bar_chart({row[k[0]]: row[k[1]] for row in rows})
    if r.get("citations"):
        st.subheader("Sources")
        for c in r["citations"]:
            with st.expander(f"[{c['chunk_id']}] {c['source']} / {c['section']}"):
                st.write(c["text"])
    with st.expander("Agent trace"): st.json(r["trace"])
