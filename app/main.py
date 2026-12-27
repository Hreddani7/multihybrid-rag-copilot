"""FastAPI service. Run: uvicorn app.main:app --reload --port 8000
Docs at http://127.0.0.1:8000/docs"""
from fastapi import FastAPI
from pydantic import BaseModel
from .graph import ask, get_index
from .sql_engine import schema_text, execute_sql
from . import llm

app = FastAPI(title="Multi-Hybrid RAG + Text-to-SQL Analytical Copilot", version="1.0.0")

class AskRequest(BaseModel):
    question: str

class SqlRequest(BaseModel):
    sql: str

@app.get("/health")
def health():
    idx = get_index()
    return {"status": "ok", "chunks": idx.N, "embedder": idx.embedder,
            "ollama_available": llm.ollama_available()}

@app.post("/ask")
def ask_endpoint(req: AskRequest):
    return ask(req.question)

@app.get("/schema")
def schema():
    return {"schema": schema_text()}

@app.post("/sql")
def sql_endpoint(req: SqlRequest):
    """Read-only SQL playground; same validator as the agent."""
    try:
        return execute_sql(req.sql)
    except Exception as e:
        return {"error": str(e)}
