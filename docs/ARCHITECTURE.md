# Architecture — how it works, layer by layer

![Architecture](assets/architecture.png)
![Pipeline animation](assets/pipeline_animation.gif)

## The idea in one line
Documents answer **why**, SQL answers **how much**, the router decides,
every answer is grounded with citations and/or the exact SQL shown.

## Offline ingestion
1. Documents (`.md`/`.txt`, PDF via PyMuPDF with page metadata) are split on
   headings, then into ~90-word chunks with overlap. Each chunk keeps
   `{chunk_id, source, section}` — that metadata becomes the citation.
2. Two indexes are built over the same chunks:
   - **Dense**: Ollama `nomic-embed-text` embeddings when Ollama is running;
     otherwise TF-IDF + truncated SVD (LSA) dense vectors via numpy.
   - **Sparse**: BM25 (k1=1.2, b=0.75) for exact terms (tickers, thresholds, codes).
3. The relational side is a sales database (`sales`, `products`, `regions`)
   plus a data dictionary used for schema linking.

## Online query path (LangGraph)
`router -> retrieve -> text_to_sql -> answer`, with a trace recorded per node.

1. **Router** scores document cues (why, policy, threshold...) vs SQL cues
   (how much, total, by region...) and labels DOC / SQL / HYBRID. NER extracts
   regions, products, channels, years, quarters. A metric + year alone is NOT
   a SQL signal: "Why did revenue fall in 2025?" stays a document question.
2. **Retrieve** (DOC/HYBRID): dense top-20 + BM25 top-20, fused by Reciprocal
   Rank Fusion, reranked (CrossEncoder if installed, else transparent
   cross-features: coverage, phrase, title, number match). Tuned defaults
   come from the grid search in `eval/results.md`.
3. **Text-to-SQL** (SQL/HYBRID): hybrid questions are decomposed first so
   entities from the document clause cannot leak into SQL filters. Schema
   linking sends only relevant tables. Generation is local Ollama with
   schema-constrained JSON, or the deterministic grammar fallback. Then the
   **validator** enforces: one statement, SELECT only, allowlisted
   tables/columns (sqlglot AST), forced LIMIT, read-only connection, row cap.
   `DROP TABLE sales` through any interface is rejected — there is a test.
4. **Answer**: the LLM (or extractive fallback) answers only from retrieved
   chunks + SQL result. Citations are verified against retrieved chunk IDs.
   Weak evidence (top BM25 below the tuned threshold, or failed SQL) triggers
   an explicit abstention instead of a confident invention. Out-of-domain
   probes ("capital of Japan") abstain 5/5.
5. **Confidence**: XGBoost calibrator over rerank score, dense/BM25 agreement,
   SQL success, row count, route. Trained on gold outcomes with a holdout
   estimate; heuristic fallback is always labelled as such.

## Interfaces
- CLI: `python -m app.cli "..."` — route, answer, SQL, citations, trace.
- FastAPI: `POST /ask`, `GET /health`, `GET /schema`, `POST /sql` (guarded).
- MCP tools over stdio JSON-RPC: `search_docs`, `get_schema`, `run_sql`, `ask_copilot`.
- Streamlit UI with answer, SQL, table/chart, sources, trace.
- Docker Compose, with Ollama reached on the host.

## Failure modes (by design, measured)
- Retrieval top-1 misses on ambiguous questions (listed in eval/results.md);
  Recall@5 still contains the right document, so the answer layer sees it.
- Deterministic SQL grammar breaks on window functions, second-highest,
  per-unit ratios and period comparisons (adversarial probes, 6/10).
  The Ollama generator is the path for those; the validator still applies.
- Confidence is calibrated on 80 questions: a ranking signal, not a probability.
- Small synthetic corpus: metrics saturate. The harness is the deliverable
  that survives contact with a real corpus.
