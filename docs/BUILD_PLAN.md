# Multi-Hybrid RAG + Text-to-SQL Analytical Copilot — Build Plan

For: Hamza Reddani — Project 1 on CV (LangGraph, MCP, PyTorch)
Status: architecture proposed 27 Dec 2026, awaiting domain + LLM confirmation before code

## 1. Verdict: is it logical?

Yes. The logic is one sentence:

**Documents answer WHY, SQL answers HOW MUCH, the router decides, every answer is grounded.**

- An LLM alone hallucinates numbers.
- RAG alone cannot aggregate, filter or join (it retrieves text, it does not compute).
- SQL alone cannot explain a policy, a report or a definition.
- Real analyst questions mix both: "Why did revenue drop in Q3, and by how much per region?"
  The first half lives in a report, the second half lives in a table.

That mix is the whole value of the project. The router + grounding + evaluation
are what separate it from a chatbot demo.

Risk, stated plainly: the CV version lists everything at once (LangGraph, MCP,
XGBoost calibration, NER, PySpark, FastAPI/Docker). Built all at once it is
indefensible. Built in the phases below, each claim becomes true in order.

## 2. Goal

A non-technical stakeholder asks a question in natural language (EN/FR) and gets:

1. A direct answer, grounded, with citations (document + page) and/or the exact SQL shown.
2. The result table and a chart when the question is analytical.
3. An honest "I don't have enough evidence" when retrieval or SQL confidence is low.
4. Latency and confidence visible, so a manager can judge trust.

Interview goal: you can explain every box, show metrics, and show a failure case
you fixed. That is what BCG X / Deloitte / Oracle interviewers probe.

## 3. Concrete demo domain (proposed default, to confirm)

Finance / business analytics, because it matches your dual profile:

- Documents: 10-20 PDFs (annual reports, market notes, internal policy-style docs).
- Database: DuckDB first (zero setup), PostgreSQL later. Tables e.g.
  `sales(date, region, product, revenue, units)`, `customers(...)`, `products(...)`,
  plus a data dictionary describing every table/column in plain words.
- Gold set: 80 questions you write yourself — 30 document, 30 SQL, 20 hybrid —
  each with gold chunks or gold SQL. This set drives all evaluation.

Alternative domains: banking risk, retail, HR. The architecture does not change,
only the data. Pick one and do not switch mid-build.

## 4. Architecture

See `pipeline_architecture.png`.

### Offline ingestion (documents)
PDF -> PyMuPDF text extraction (keep page numbers) -> chunking
(400-600 tokens, 80 overlap, split on headings first) -> embeddings
(multilingual model for EN/FR, e.g. multilingual-e5-small or nomic-embed-text via Ollama)
-> Chroma (local, simple) with metadata {source, page, chunk_id}.
In parallel: BM25 index over the same chunks (rank_bm25).

PySpark belongs here only as a Phase 3 batch-ingestion module for large corpora.
For 20 PDFs, pandas is honest and faster to defend.

### Online query path (LangGraph state machine)
State: question, route, sub_questions, retrieved_chunks, sql, sql_result,
answer, citations, confidence.

Nodes:
1. `router` — classify DOC / SQL / HYBRID. Start rule-based + LLM JSON output
   {route, reason}; measure router accuracy on the gold set.
2. `decompose` — hybrid questions split into a doc sub-question + a SQL sub-question.
3. `retrieve` — dense top-20 + BM25 top-20 -> Reciprocal Rank Fusion (k=60)
   -> cross-encoder rerank (ms-marco-MiniLM) -> top-5 chunks with citations.
4. `text_to_sql` — schema linking first (send only relevant tables + dictionary),
   LLM writes one SQL query, schema-constrained JSON {sql, explanation}.
5. `validate_sql` — parse with sqlglot; reject anything that is not a single
   SELECT; table/column allowlist; force LIMIT; read-only connection; timeout.
   On error, one repair loop with the error message, then abstain.
6. `answer` — LLM answers ONLY from retrieved chunks + SQL result.
   Every factual claim carries [source, page] or the SQL. No evidence = abstain.
7. `confidence` — Phase 1: reranker score + SQL validation result + citation coverage.
   Phase 3: XGBoost calibrator trained on gold-set outcomes (features: rerank score,
   BM25/dense agreement, SQL repair count, result row count). Do not claim XGBoost
   before this exists.

### Tools / MCP
Expose three tools with clean signatures: `search_docs(query, k)`,
`get_schema()`, `run_sql(sql)`. First as plain Python functions used by LangGraph,
then wrapped as an MCP server in Phase 3. Same functions, two interfaces.

### Serving
FastAPI `POST /ask` -> {answer, citations, sql, table, chart_spec, confidence, latency_ms}.
Streamlit UI: question box, answer, citation expanders, SQL expander, table + chart.
Docker Compose: api + ui (+ postgres when you migrate). LLM behind one interface:
local Ollama (privacy, free, slower) or an API model (faster, key needed).
Pick one for the MVP; the interface makes switching a config change.

### NER
Phase 2: extract entities/dates/amounts from the question (spaCy or LLM JSON)
to pre-filter retrieval metadata and SQL WHERE clauses. Useful, not core.

## 5. Repo structure

```
multihybrid-copilot/
  README.md                # pitch, architecture pic, metrics table, demo GIF
  docker-compose.yml
  app/
    main.py                # FastAPI
    graph.py               # LangGraph nodes + state
    router.py
    rag/
      ingest.py            # PDF -> chunks -> Chroma + BM25
      retrieve.py          # dense + BM25 + RRF + rerank
    sql/
      schema.py            # data dictionary + schema linking
      generate.py          # Text-to-SQL prompt + JSON parsing
      validate.py          # sqlglot guardrails
    llm.py                 # one interface: Ollama or API
    confidence.py
  ui/streamlit_app.py
  data/
    docs/                  # PDFs
    analytics.duckdb
    gold_questions.jsonl   # 80 gold Qs: route, gold chunks / gold SQL
  eval/
    run_eval.py            # Recall@k, MRR, nDCG, SQL exec accuracy, router acc, latency
    results.md             # dated metrics, honest failures
  tests/
    test_sql_validator.py  # DROP/UPDATE/multi-statement must be rejected
    test_router.py
```

## 6. Build phases (each ends runnable + measurable)

- Phase 0 — Data (half day): pick domain, load DuckDB tables, write data dictionary,
  collect PDFs, write 80 gold questions. No model code yet.
- Phase 1 — Hybrid RAG only: ingestion, dense+BM25+RRF+rerank, cited answers,
  abstention. Measure Recall@5 / MRR on the 30 doc questions.
  Compare dense-only vs hybrid vs hybrid+rerank in a small table. This table is gold in interview.
- Phase 2 — Text-to-SQL only: schema linking, generation, validator, repair loop,
  result table + auto chart. Measure execution accuracy on the 30 SQL questions.
- Phase 3 — Router + hybrid fusion: LangGraph wiring, decomposition, fused answers,
  confidence v1, MCP server wrapper, NER pre-filter, XGBoost calibrator if gold data allows.
- Phase 4 — Product: FastAPI + Streamlit + Docker, README with architecture pic +
  metrics + failure cases, 90-second demo video, push to GitHub.

Rule: do not start a phase until the previous phase's metric is written in eval/results.md.

## 7. Evaluation (what makes it a data-science project, not a demo)

- Retrieval: Recall@k, MRR, nDCG@5 — dense vs BM25 vs hybrid vs +rerank.
- SQL: execution accuracy (result matches gold result), valid-SQL rate, repair rate.
- Router: accuracy + confusion matrix on 80 gold questions.
- Answer: faithfulness (claims supported by citations — manual check on 30 answers first),
  abstention precision (when it abstains, was it right?).
- System: p50/p95 latency per route.

## 8. Safety guardrails

- SQL: SELECT only, single statement, allowlisted tables, LIMIT forced, read-only user, timeout.
- Documents are untrusted input: instructions inside a PDF are data, never commands.
- No answer without evidence; show SQL and citations always.
- Secrets in .env, never in code or GitHub.

## 9. Your 30-second pitch

"I built an analytical copilot that routes each question to the right source:
hybrid RAG with citations for documents, validated Text-to-SQL for numbers,
and both fused for mixed questions. LangGraph orchestrates it, the tools are
exposed over MCP, and I evaluated it on 80 gold questions — retrieval Recall@5,
SQL execution accuracy and router accuracy are in the README, with the failures."

## 10. Decisions needed from Hamza before code

1. Domain: finance/business analytics (proposed) or another?
2. LLM: local Ollama or API model?
3. Start Phase 0+1 now as a runnable repo zip you run on your machine?
