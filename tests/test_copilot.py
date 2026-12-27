"""Run: python -m pytest tests/ -q   (or python -m unittest discover tests)"""
import unittest
from app.data_gen import main as gen_data
gen_data()
from app.graph import ask
from app.router import route
from app.sql_engine import validate_sql, execute_sql, generate_sql
from app.rag import load_chunks, HybridIndex
from app.mcp_server import handle

class TestRouter(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(route("Why did Lending weaken in Q3 2025?")["route"], "DOC")
        self.assertEqual(route("Total revenue by region in 2025")["route"], "SQL")
        self.assertEqual(route("Why did Lending weaken, and how much revenue in 2025?")["route"], "HYBRID")

class TestSqlGuardrails(unittest.TestCase):
    def test_rejects_writes(self):
        for bad in ["DROP TABLE sales", "DELETE FROM sales", "UPDATE sales SET revenue_mad=0",
                    "SELECT * FROM sales; DROP TABLE sales", "SELECT x FROM users",
                    "INSERT INTO sales VALUES (1)"]:
            ok, _ = validate_sql(bad); self.assertFalse(ok, bad)
    def test_accepts_select_and_forces_limit(self):
        ok, sql = validate_sql("SELECT region FROM sales")
        self.assertTrue(ok); self.assertIn("LIMIT", sql.upper())
    def test_execution(self):
        r = execute_sql("SELECT SUM(revenue_mad) AS rev FROM sales WHERE year=2025")
        self.assertGreater(r["rows"][0]["rev"], 0)

class TestRag(unittest.TestCase):
    def test_hybrid_retrieval_finds_policy(self):
        idx = HybridIndex(load_chunks())
        hits = idx.search("loan approval above 500000 MAD senior credit committee", top_k=3)
        self.assertEqual(hits[0]["source"], "credit_risk_policy.md")

class TestAgent(unittest.TestCase):
    def test_doc_answer_has_valid_citation(self):
        r = ask("What approval is required for a loan above 500000 MAD?")
        self.assertFalse(r["abstained"]); self.assertTrue(r["citation_check"]["valid"])
        self.assertEqual(r["citation_check"]["invalid"], [])
    def test_sql_answer(self):
        r = ask("Total revenue by region in 2025")
        self.assertEqual(r["route"], "SQL"); self.assertEqual(len(r["sql_result"]["rows"]), 5)
    def test_hybrid_answer(self):
        r = ask("Why did Lending weaken in Q3 2025, and how much revenue did Lending make in Casablanca in Q3 2025?")
        self.assertEqual(r["route"], "HYBRID"); self.assertTrue(r["citations"]); self.assertTrue(r["sql"])
    def test_abstains_out_of_domain(self):
        self.assertTrue(ask("What is the capital of Japan?")["abstained"])
    def test_trace_complete(self):
        r = ask("Total revenue by region in 2025")
        self.assertEqual([t["node"] for t in r["trace"]],
                         ["router", "retrieve", "text_to_sql", "answer"])

class TestMcp(unittest.TestCase):
    def test_tools_list_and_call(self):
        names = [t["name"] for t in handle({"method": "tools/list", "id": 1})["result"]["tools"]]
        self.assertEqual(names, ["search_docs", "get_schema", "run_sql", "ask_copilot"])
        bad = handle({"method": "tools/call", "id": 2,
                      "params": {"name": "run_sql", "arguments": {"sql": "DROP TABLE sales"}}})
        self.assertIn("error", bad)

class TestApi(unittest.TestCase):
    def test_health_and_ask(self):
        try:
            from fastapi.testclient import TestClient
            from app.main import app
        except ImportError:
            self.skipTest("fastapi not installed")
        client = TestClient(app)
        self.assertEqual(client.get("/health").json()["status"], "ok")
        r = client.post("/ask", json={"question": "Total revenue by region in 2025"}).json()
        self.assertEqual(r["route"], "SQL")

if __name__ == "__main__":
    unittest.main()
