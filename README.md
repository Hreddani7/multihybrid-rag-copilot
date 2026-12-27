# Multi-Hybrid RAG + Text-to-SQL Analytical Copilot

**Documents answer WHY. SQL answers HOW MUCH. The router decides. Every answer is grounded.**

A finance-domain analytical copilot that routes each natural-language question to
hybrid RAG over documents, validated Text-to-SQL over a relational database, or
both fused together — orchestrated as a LangGraph agent, exposed as MCP tools,
served by FastAPI, and evaluated on an 80-question gold set with the failures
published, not hidden.

![Architecture](docs/assets/architecture.png)

![Pipeline animation](docs/assets/pipeline_animation.gif)

## Why this exists

An LLM alone hallucinates numbers. RAG alone cannot aggregate or join.
SQL alone cannot explain a policy. Real analyst questions mix both:
*"Why did Lending weaken in Q3 2025, and how much revenue did it make in Casablanca?"*
This system decomposes that question, retrieves cited evidence, generates and
**validates** SQL, executes it read-only, and answers with citations, the exact
SQL, a confidence score, and an honest abstention when evidence is weak.

## Architecture

- **Router** (`app/router.py`) — DOC / SQL / HYBRID classification with reasons in the trace; NER extracts regions, products, channels, periods.
- **Hybrid RAG** (`app/rag.py`) — dense embeddings (Ollama `nomic-embed-text`, TF-IDF+SVD fallback) + BM25, Reciprocal Rank Fusion, cross-feature reranking (CrossEncoder if installed). Tuned defaults: `rrf_k=10, dense_w=1, bm25_w=0.5` from a 20-point grid search.
- **Text-to-SQL** (`app/sql_engine.py`) — schema linking, local Ollama generation with schema-constrained JSON (deterministic grammar fallback), then a hard validator: single SELECT, table/column allowlist (sqlglot), forced LIMIT, read-only connection.
- **Agent graph** (`app/graph.py`) — LangGraph nodes `router -> retrieve -> text_to_sql -> answer`, full trace per run, citation verification, abstention on weak evidence.
- **Confidence** (`app/confidence.py`) — XGBoost calibrator trained on gold outcomes (heuristic fallback, always labelled).
- **MCP tools** (`app/mcp_server.py`) — `search_docs`, `get_schema`, `run_sql`, `ask_copilot` over stdio JSON-RPC.
- **Serving** — FastAPI (`/ask`, `/health`, `/schema`, `/sql`), Streamlit UI, Docker Compose.
- **Scale-out** — optional PySpark batch ingestion module (`app/pyspark_ingest.py`); SQLite demo DB with a DuckDB/PostgreSQL-compatible schema.

Full detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Results (critical, reproducible)

Gold set: 80 questions (30 DOC / 30 SQL / 20 HYBRID) over 12 finance documents
(36 chunks) and a 2,700-row sales database. Embedder in this run: `tfidf-svd`
(Ollama not running in the evaluation environment — re-run locally for nomic embeddings).

| Metric | Result |
|---|---|
| Retrieval Recall@5 (hybrid+rerank) | 1.0 |
| Retrieval MRR: BM25 / dense / hybrid / +rerank | 0.883 / 0.927 / 0.927 / 0.94 |
| Retrieval nDCG@5 (hybrid+rerank) | 0.93 |
| Router accuracy | 0.988 (79/80) |
| SQL execution accuracy (in-scope) | 1.0 (50/50) |
| Adversarial SQL probes (unseen phrasings) | 6/10 |
| Hybrid end-to-end success (strict) | 16/20 |
| Confidence holdout accuracy (XGBoost) | 0.926 |
| Abstention on out-of-domain probes | 5/5 |
| Latency p50 / p95 (fallback engines) | 13.1 ms / 79.7 ms |

![Retrieval metrics](docs/assets/retrieval_metrics.png)

![System scorecard](docs/assets/system_scorecard.png)

**Read the failures before quoting the wins:** [eval/results.md](eval/results.md)
lists every top-1 retrieval failure, the adversarial SQL probes that break
(cumulative/window, second-highest, per-unit, period comparison), and the caveats:
36 chunks is tiny (Recall@5 saturates), in-scope SQL accuracy measures the
deterministic generator, and confidence is a ranking signal, not a probability.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.data_gen          # build demo DB + documents + gold set
python -m app.cli "Why did Lending weaken in Q3 2025, and how much revenue did Lending make in Casablanca in Q3 2025?"
uvicorn app.main:app --port 8000   # API + docs at http://127.0.0.1:8000/docs
```

With local Ollama running (`ollama serve`, models `qwen2.5:7b` + `nomic-embed-text`),
embeddings, SQL generation and answer synthesis switch to the local LLM
automatically. Without it, deterministic fallbacks keep everything runnable —
and every response labels which engine produced it.

## Test and evaluate

```bash
pip install pytest httpx matplotlib pillow
python -m pytest tests/ -q      # 12 tests: router, guardrails, RAG, agent, MCP, API
python -m eval.run_eval         # regenerates eval/results.json + results.md
python -m scripts.make_assets   # regenerates the charts + GIF above
```

Step-by-step guide with expected outputs: [docs/HOW_TO_TEST.md](docs/HOW_TO_TEST.md)

## Example

```text
$ python -m app.cli "Total revenue by region in 2025"
Route: SQL | graph: langgraph | confidence: ... | ... ms
Answer: From the database: region=Casablanca, total_revenue=10,311,426.56; ...
SQL: SELECT region, SUM(revenue_mad) AS total_revenue FROM sales
     WHERE year=2025 GROUP BY region ORDER BY total_revenue DESC
```

## Limitations and next steps

- Demo corpus is small and synthetic (fictional Atlas Finance); metrics will drop on real corpora — that is expected and measurable with the same harness.
- Deterministic SQL grammar covers aggregation/filter/group/top-N/growth/share/margin/join patterns; window functions and comparisons need the Ollama generator.
- Next: larger corpus with PDF ingestion, cross-encoder reranking by default, PostgreSQL backend, faithfulness scoring with an LLM judge, per-user access control on tables.

## Author

Hamza Reddani — Data Scientist & AI Engineer. Dual Master's (Data Science &
Software Engineering; Financial Markets & Trading).
