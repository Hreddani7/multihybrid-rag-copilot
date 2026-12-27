"""Agent graph (LangGraph when installed, identical node sequence otherwise).

Nodes: router -> retrieve (DOC/HYBRID) -> text_to_sql (SQL/HYBRID) -> answer.
Every run returns a trace so the UI/README can show exactly what happened.
"""
import re, time
from .config import TOP_K
from .rag import load_chunks, HybridIndex, tokens
from .router import route as route_question
from .ner import extract_entities
from .sql_engine import generate_sql, execute_sql
from . import confidence, llm

_INDEX = None
def get_index():
    global _INDEX
    if _INDEX is None: _INDEX = HybridIndex(load_chunks())
    return _INDEX

def _sentences(text): return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 25]

def node_router(state):
    r = route_question(state["question"])
    state.update({"route": r["route"], "entities": extract_entities(state["question"])})
    state["trace"].append({"node": "router", **r, "entities": state["entities"]})
    return state

def node_retrieve(state):
    if state["route"] not in ("DOC", "HYBRID"):
        state["trace"].append({"node": "retrieve", "skipped": True})
    if state["route"] in ("DOC", "HYBRID"):
        state["chunks"] = get_index().search(state["question"], top_k=TOP_K)
        state["trace"].append({"node": "retrieve", "embedder": get_index().embedder,
            "hits": [{"source": c["source"], "section": c["section"],
                      "score": round(c["score"], 4)} for c in state["chunks"]]})
    return state

def node_sql(state):
    if state["route"] not in ("SQL", "HYBRID"):
        state["trace"].append({"node": "text_to_sql", "skipped": True})
    if state["route"] in ("SQL", "HYBRID"):
        sql, engine = generate_sql(state["question"])
        state["sql"], state["sql_engine"] = sql, engine
        try:
            state["sql_result"] = execute_sql(sql)
            state["trace"].append({"node": "text_to_sql", "engine": engine, "sql": sql,
                                   "rows": len(state["sql_result"]["rows"])})
        except Exception as e:   # one honest failure, no silent retry loop
            state["sql_error"] = str(e)
            state["trace"].append({"node": "text_to_sql", "engine": engine,
                                   "sql": sql, "error": str(e)})
    return state

def verify_citations(answer, chunks):
    """Every [source#chunk] citation in the answer must exist in retrieved chunks."""
    cited = re.findall(r"\[([^\]]+#[^\]]+)\]", answer)
    valid = {c["chunk_id"] for c in chunks}
    return {"cited": cited, "valid": [c for c in cited if c in valid],
            "invalid": [c for c in cited if c not in valid]}

def node_answer(state):
    chunks, result = state.get("chunks") or [], state.get("sql_result")
    conf, engine, _ = confidence.score(state)
    state["confidence"], state["confidence_engine"] = conf, engine
    evidence = "\n".join(f"[{c['chunk_id']}] ({c['source']}, {c['section']}) {c['text']}" for c in chunks)
    table = ""
    if result and result["rows"]:
        table = "SQL result rows: " + "; ".join(
            ", ".join(f"{k}={v:,.2f}" if isinstance(v, float) else f"{k}={v}"
                      for k, v in row.items()) for row in result["rows"][:10])
    prompt = (f"Answer using ONLY this evidence. Cite document claims as [chunk_id]. "
              f"If evidence is insufficient, say so.\nEvidence:\n{evidence}\n{table}\n"
              f"Question: {state['question']}")
    text = llm.generate(prompt)
    state["answer_engine"] = "ollama" if text else "extractive-fallback"
    if not text:
        parts = []
        if chunks and state["route"] in ("DOC", "HYBRID"):
            best = chunks[0]
            sents = _sentences(best["text"])[:2]
            parts.append(" ".join(sents) + f" [{best['chunk_id']}]")
            if (len(chunks) > 1 and chunks[1]["source"] != best["source"]
                    and chunks[1].get("rerank", 0) >= 0.8 * best.get("rerank", 0)):
                s2 = _sentences(chunks[1]["text"])[:1]
                if s2: parts.append(s2[0] + f" [{chunks[1]['chunk_id']}]")
        if table:
            parts.append("From the database: " + table.replace("SQL result rows: ", "") + ".")
        text = " ".join(parts).strip()
    # Abstention: weak evidence must not become a confident answer.
    qt = set(tokens(state["question"]))
    coverage = (len(qt & set(tokens(chunks[0]["section"] + " " + chunks[0]["text"])))
                / max(len(qt), 1)) if chunks else 0.0
    state["top_coverage"] = round(coverage, 3)
    # Threshold tuned on gold vs out-of-domain probes (see eval/results.md):
    # gold DOC top BM25 >= 4.78, OOD probes <= 2.74 or no hit at all.
    weak_doc = state["route"] == "DOC" and (not chunks or chunks[0].get("bm25", 0) < 4.0)
    weak_sql = state["route"] == "SQL" and not result
    if weak_doc or weak_sql or not text:
        text = ("I do not have enough evidence in the documents/database to answer "
                "this reliably. Try rephrasing, or add the missing source.")
        state["abstained"] = True
    else:
        state["abstained"] = False
    state["answer"] = text
    state["citation_check"] = verify_citations(text, chunks)
    state["trace"].append({"node": "answer", "engine": state["answer_engine"],
                           "confidence": conf, "confidence_engine": engine,
                           "abstained": state["abstained"],
                           "citations": state["citation_check"]})
    return state

NODES = [node_router, node_retrieve, node_sql, node_answer]

def ask(question):
    t0 = time.time()
    state = {"question": question, "trace": [], "chunks": [], "sql_result": None}
    try:
        from langgraph.graph import StateGraph, END
        from typing import TypedDict
        class S(TypedDict, total=False):
            question: str; trace: list; chunks: list; sql_result: object
            route: str; entities: dict; sql: str; sql_engine: str; sql_error: str
            answer: str; confidence: float; confidence_engine: str
            answer_engine: str; abstained: bool; citation_check: dict; top_coverage: float
        g = StateGraph(S)
        for name, fn in zip(["router", "retrieve", "text_to_sql", "answer"], NODES):
            g.add_node(name, fn)
        g.set_entry_point("router")
        g.add_edge("router", "retrieve"); g.add_edge("retrieve", "text_to_sql")
        g.add_edge("text_to_sql", "answer"); g.add_edge("answer", END)
        state = g.compile().invoke(state)
        state["graph_engine"] = "langgraph"
    except ImportError:
        for fn in NODES: state = fn(state)
        state["graph_engine"] = "sequential-fallback (langgraph not installed)"
    state["latency_ms"] = round((time.time() - t0) * 1000, 1)
    # JSON-friendly chunks
    state["citations"] = [{"chunk_id": c["chunk_id"], "source": c["source"],
                           "section": c["section"], "score": round(c["score"], 4),
                           "text": c["text"]} for c in state.get("chunks") or []]
    state.pop("chunks", None)
    return state
