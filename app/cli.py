"""CLI demo: python -m app.cli "Total revenue by region in 2025" """
import json, sys
from .graph import ask
def main():
    q = " ".join(sys.argv[1:]) or "Why did Lending weaken in Q3 2025, and how much revenue did Lending make in Casablanca in Q3 2025?"
    r = ask(q)
    print(f"Route: {r['route']} | graph: {r['graph_engine']} | confidence: {r['confidence']} ({r['confidence_engine']}) | {r['latency_ms']} ms")
    print("\nAnswer:", r["answer"])
    if r.get("sql"): print("\nSQL:", r["sql"])
    if r.get("citations"):
        print("\nCitations:")
        for c in r["citations"][:3]: print(f"  [{c['chunk_id']}] {c['source']} / {c['section']} (score {c['score']})")
    print("\nTrace:", json.dumps([t["node"] for t in r["trace"]]))
if __name__ == "__main__": main()
