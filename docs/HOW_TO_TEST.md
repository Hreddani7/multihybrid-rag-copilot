# How to test everything (Windows / Linux / macOS)

## 0. Setup (once)
```bash
cd multihybrid-rag-copilot
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
pip install pytest httpx matplotlib pillow
python -m app.data_gen
```
Expected: `DB rows=2700 docs=12 gold=80`

Optional local LLM: start Ollama (`ollama serve`) with `qwen2.5:7b` and
`nomic-embed-text` pulled. Everything below works with or without it;
responses label the engine used (`ollama` vs fallback).

## 1. Automated tests (12 tests)
```bash
python -m pytest tests/ -q
```
Expected: `12 passed`. Covers router, SQL guardrails (DROP/DELETE/UPDATE
rejected), hybrid retrieval, DOC/SQL/HYBRID agent answers, citation validity,
abstention, trace completeness, MCP tools, FastAPI health + ask.

## 2. CLI — the three routes
```bash
python -m app.cli "Why did Lending revenue come under pressure in Q3 2025?"
python -m app.cli "Total revenue by region in 2025"
python -m app.cli "Why did Lending weaken in Q3 2025, and how much revenue did Lending make in Casablanca in Q3 2025?"
python -m app.cli "What is the capital of Japan?"
```
Expected routes: DOC, SQL, HYBRID, then an honest abstention.
Check: citations like `[q3_2025_review.md#0]`, SQL shown, trace printed.

## 3. API
```bash
uvicorn app.main:app --port 8000
```
Open http://127.0.0.1:8000/docs and try `POST /ask`.
`GET /health` shows chunk count, embedder and Ollama availability.
Try `POST /sql` with `DROP TABLE sales` — it must return an error, not execute.

## 4. MCP tools
```bash
python -m app.mcp_server
```
Paste one JSON line at a time:
```json
{"jsonrpc":"2.0","id":1,"method":"tools/list"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run_sql","arguments":{"sql":"SELECT region, SUM(revenue_mad) AS rev FROM sales WHERE year=2025 GROUP BY region ORDER BY rev DESC LIMIT 2"}}}
```

## 5. Evaluation + assets (the critical results)
```bash
python -m eval.run_eval
python -m scripts.make_assets
```
Expected: metrics printed; `eval/results.md` regenerated with retrieval modes,
tuning winner, router/SQL/agent/confidence results, adversarial probes and the
honest failure lists. Charts + GIF land in `docs/assets/`.

## 6. UI (optional)
```bash
pip install streamlit
streamlit run ui/streamlit_app.py
```

## 7. Docker (optional)
```bash
docker compose up --build
```
API on http://127.0.0.1:8000, Ollama reached on the host machine.

## 8. Push to GitHub
```bash
git init && git add . && git commit -m "Multi-Hybrid RAG + Text-to-SQL Analytical Copilot"
git branch -M main
git remote add origin https://github.com/Hreddani7/multihybrid-rag-copilot.git
git push -u origin main
```
(Create the empty repo on GitHub first, without README, to avoid conflicts.)
