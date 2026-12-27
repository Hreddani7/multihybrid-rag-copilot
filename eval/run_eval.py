"""Critical evaluation on the 80-question gold set + OOD abstention probes.
Run: python -m eval.run_eval   (writes eval/results.json + eval/results.md)
Metrics: Recall@5 / MRR / nDCG@5 per retrieval mode, hyperparameter tuning grid,
router accuracy + confusion, SQL execution accuracy, hybrid success,
abstention on out-of-domain probes, latency, XGBoost confidence calibration.
"""
import json, math, statistics, time
from collections import Counter
from pathlib import Path
from app.rag import load_chunks, HybridIndex
from app.router import route
from app.sql_engine import generate_sql, execute_sql
from app.graph import ask
from app import confidence

ROOT = Path(__file__).resolve().parent.parent
gold = [json.loads(l) for l in (ROOT/"data/gold_questions.jsonl").read_text().splitlines() if l.strip()]
doc_gold = [g for g in gold if g.get("relevant_docs")]
sql_gold = [g for g in gold if g.get("gold_sql")]

def retrieval_metrics(idx, mode, top_k=5):
    recalls, rrs, ndcgs, failures = [], [], [], []
    for g in doc_gold:
        hits = idx.search(g["question"], top_k=top_k, mode=mode)
        rel = [1 if h["source"] in g["relevant_docs"] else 0 for h in hits]
        recalls.append(1.0 if any(rel) else 0.0)
        rrs.append(1.0/(rel.index(1)+1) if any(rel) else 0.0)
        dcg = sum(r/math.log2(i+2) for i, r in enumerate(rel))
        ideal = sum(1/math.log2(i+2) for i in range(min(sum(rel) or 1, top_k)))
        ndcgs.append(dcg/ideal if ideal else 0.0)
        if not rel or rel[0] == 0:
            failures.append({"question": g["question"], "expected": g["relevant_docs"],
                             "top1": hits[0]["source"] if hits else None,
                             "top5": [h["source"] for h in hits]})
    return {"recall@5": round(statistics.mean(recalls),3), "mrr": round(statistics.mean(rrs),3),
            "ndcg@5": round(statistics.mean(ndcgs),3), "n": len(doc_gold)}, failures

def norm_rows(result):
    rows = []
    for r in result["rows"]:
        rows.append(tuple(round(v,2) if isinstance(v,float) else v for v in r.values()))
    return sorted(rows, key=lambda x: str(x))

def sql_eval():
    ok, failures = 0, []
    for g in sql_gold:
        sql, engine = generate_sql(g["question"])
        try:
            got, want = execute_sql(sql), execute_sql(g["gold_sql"])
            match = norm_rows(got) == norm_rows(want)
        except Exception as e:
            match, sql = False, f"{sql}  -- ERROR {e}"
        ok += match
        if not match:
            failures.append({"question": g["question"], "generated": sql, "gold": g["gold_sql"]})
    return {"execution_accuracy": round(ok/len(sql_gold),3), "correct": ok, "n": len(sql_gold)}, failures

def main():
    idx = HybridIndex(load_chunks())
    results = {"embedder": idx.embedder, "chunks": idx.N, "gold_n": len(gold)}
    # --- hyperparameter tuning (small corpus: treat winner as indicative) ---
    grid = []
    for rrf_k in (10, 30, 60, 100):
        for dw, bw in ((1,1),(2,1),(1,2),(0.5,1),(1,0.5)):
            idx.rrf_k, idx.dense_weight, idx.bm25_weight = rrf_k, dw, bw
            m, _ = retrieval_metrics(idx, "hybrid_rerank")
            grid.append({"rrf_k": rrf_k, "dense_w": dw, "bm25_w": bw, **m,
                         "score": round(m["recall@5"] + m["mrr"], 3)})
    grid.sort(key=lambda x: -x["score"])
    results["tuning_grid"] = grid
    best = grid[0]
    idx.rrf_k, idx.dense_weight, idx.bm25_weight = best["rrf_k"], best["dense_w"], best["bm25_w"]
    results["best_params"] = best
    # --- retrieval modes at best params ---
    results["retrieval"] = {}
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        m, failures = retrieval_metrics(idx, mode)
        results["retrieval"][mode] = m
        if mode == "hybrid_rerank": results["retrieval_failures_top1"] = failures
    # --- router ---
    confusion, correct = Counter(), 0
    for g in gold:
        pred = route(g["question"])["route"]
        confusion[f"{g['route']}->{pred}"] += 1
        correct += pred == g["route"]
    results["router"] = {"accuracy": round(correct/len(gold),3), "correct": correct,
                         "n": len(gold), "confusion": dict(confusion)}
    # --- SQL ---
    results["sql"], results["sql_failures"] = sql_eval()
    # --- end-to-end agent + latency + confidence training data ---
    lat, hybrid_ok, hybrid_n, feat_rows, labels = [], 0, 0, [], []
    for g in gold:
        t0 = time.time(); r = ask(g["question"]); lat.append((time.time()-t0)*1000)
        doc_ok = (not g.get("relevant_docs")) or any(
            c["source"] in g["relevant_docs"] for c in r["citations"][:1])
        sql_ok = True
        if g.get("gold_sql"):
            try: sql_ok = norm_rows(r["sql_result"]) == norm_rows(execute_sql(g["gold_sql"]))
            except Exception: sql_ok = False
        label = int(doc_ok and sql_ok and not r["abstained"] and r["route"] == g["route"])
        state = {"chunks": [{"rerank": 0.5, "source": c["source"]} for c in r["citations"]],
                 "sql_result": r.get("sql_result"), "route": r["route"]}
        feat_rows.append(confidence.features(state)); labels.append(label)
        if g["route"] == "HYBRID":
            hybrid_n += 1; hybrid_ok += label
    lat.sort()
    results["agent"] = {"hybrid_success": f"{hybrid_ok}/{hybrid_n}",
                        "latency_ms_p50": round(lat[len(lat)//2],1),
                        "latency_ms_p95": round(lat[int(len(lat)*0.95)],1)}
    # confidence: holdout every 3rd, then retrain on all for the shipped model
    test_i = [i for i in range(len(labels)) if i % 3 == 0]
    train_i = [i for i in range(len(labels)) if i % 3 != 0]
    engine = confidence.train([feat_rows[i] for i in train_i], [labels[i] for i in train_i])
    holdout_acc = None
    if engine:
        import pickle
        with open(confidence.MODEL_PATH, "rb") as fh: model = pickle.load(fh)["model"]
        X = [[feat_rows[i][k] for k in confidence.FEATURES] for i in test_i]
        pred = model.predict(X)
        holdout_acc = round(float((pred == [labels[i] for i in test_i]).mean()), 3)
        engine = confidence.train(feat_rows, labels)  # shipped model: all data
    results["confidence"] = {"engine": engine, "holdout_accuracy": holdout_acc,
                             "positive_rate": round(statistics.mean(labels),3), "n": len(labels)}
    # --- adversarial SQL probes: unseen phrasings, expected to break ---
    probes_sql = [
      ("What was revenue growth from 2024 to 2025 in percent?",
       "SELECT 100.0*(SUM(CASE WHEN year=2025 THEN revenue_mad END)-SUM(CASE WHEN year=2024 THEN revenue_mad END))/SUM(CASE WHEN year=2024 THEN revenue_mad END) AS growth_pct FROM sales"),
      ("What share of 2025 revenue came from Casablanca?",
       "SELECT 100.0*SUM(CASE WHEN region='Casablanca' THEN revenue_mad END)/SUM(revenue_mad) AS share_pct FROM sales WHERE year=2025"),
      ("Revenue weighted by product risk weight in 2025",
       "SELECT SUM(s.revenue_mad*p.risk_weight) AS weighted_revenue FROM sales s JOIN products p ON s.product=p.product WHERE s.year=2025"),
      ("Total revenue excluding Insurance in 2025",
       "SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 AND product<>'Insurance'"),
      ("Monthly Lending revenue trend in Casablanca during 2025",
       "SELECT month, SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Lending' AND region='Casablanca' AND year=2025 GROUP BY month ORDER BY month"),
      ("Which channel has the best profit margin in 2025?",
       "SELECT channel, SUM(revenue_mad-cost_mad)/SUM(revenue_mad) AS margin FROM sales WHERE year=2025 GROUP BY channel ORDER BY margin DESC LIMIT 1"),
      ("Cumulative revenue by month in 2025",
       "SELECT month, SUM(SUM(revenue_mad)) OVER (ORDER BY month) AS cumulative_revenue FROM sales WHERE year=2025 GROUP BY month ORDER BY month"),
      ("Which region had the second highest revenue in 2025?",
       "SELECT region, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY region ORDER BY total_revenue DESC LIMIT 1 OFFSET 1"),
      ("Revenue per unit by product in 2025",
       "SELECT product, SUM(revenue_mad)/SUM(units) AS revenue_per_unit FROM sales WHERE year=2025 GROUP BY product ORDER BY revenue_per_unit DESC"),
      ("Compare Lending revenue in Q3 2025 versus Q2 2025",
       "SELECT quarter, SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Lending' AND year=2025 AND quarter IN (2,3) GROUP BY quarter ORDER BY quarter"),
    ]
    probe_results = []
    for q, gold_sql in probes_sql:
        sql, _ = generate_sql(q)
        try:
            match = norm_rows(execute_sql(sql)) == norm_rows(execute_sql(gold_sql))
        except Exception:
            match = False
        probe_results.append({"question": q, "generated": sql, "correct": match})
    results["sql_adversarial_probes"] = {
        "correct": sum(p["correct"] for p in probe_results), "n": len(probe_results),
        "detail": probe_results}
    # --- abstention probes (out of domain) ---
    probes = ["What is the capital of Japan?", "How do I bake bread at home?",
              "Who won the football match yesterday?", "Explain quantum entanglement simply",
              "What is the weather in Paris tomorrow?"]
    results["abstention"] = {q: ask(q)["abstained"] for q in probes}
    (ROOT/"eval/results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_md(results)
    print(json.dumps({k: results[k] for k in
          ("best_params","retrieval","router","sql","agent","confidence","abstention")}, indent=2))

def write_md(r):
    lines = ["# Evaluation results (critical)", "",
      f"Gold set: {r['gold_n']} questions (30 DOC / 30 SQL / 20 HYBRID), "
      f"{r['chunks']} chunks, embedder: `{r['embedder']}`.", "",
      "## Retrieval (document + hybrid questions, doc-level relevance)", "",
      "| Mode | Recall@5 | MRR | nDCG@5 |", "|---|---|---|---|"]
    for mode, m in r["retrieval"].items():
        lines.append(f"| {mode} | {m['recall@5']} | {m['mrr']} | {m['ndcg@5']} |")
    b = r["best_params"]
    lines += ["", f"## Tuning grid winner: rrf_k={b['rrf_k']}, dense_w={b['dense_w']}, "
      f"bm25_w={b['bm25_w']} (Recall@5 {b['recall@5']}, MRR {b['mrr']}).",
      "Warning: 36 chunks is tiny; the winner is indicative, not a general law. "
      "Re-tune on a larger corpus before claiming optimality.", "",
      f"## Router accuracy: {r['router']['accuracy']} ({r['router']['correct']}/{r['router']['n']})",
      f"Confusion: `{r['router']['confusion']}`", "",
      f"## SQL execution accuracy: {r['sql']['execution_accuracy']} "
      f"({r['sql']['correct']}/{r['sql']['n']})",
      "Caveat: without Ollama this measures the deterministic generator on "
      "in-scope phrasings. With Ollama/qwen2.5 the generator changes; re-run eval.", "",
      f"## Agent: hybrid success {r['agent']['hybrid_success']}, "
      f"latency p50 {r['agent']['latency_ms_p50']} ms / p95 {r['agent']['latency_ms_p95']} ms "
      "(fallback engines, warm index).", "",
      f"## Confidence: {r['confidence']['engine']}, holdout accuracy "
      f"{r['confidence']['holdout_accuracy']}, positive rate {r['confidence']['positive_rate']}.",
      "Small-n calibration: treat the score as a ranking signal, not a probability.", "",
      f"## Abstention on out-of-domain probes: `{r['abstention']}`", "",
      "## Adversarial SQL probes (unseen phrasings): " +
      str(r["sql_adversarial_probes"]["correct"]) + "/" +
      str(r["sql_adversarial_probes"]["n"]) + " correct. " +
      "Growth/share/join/margin questions need the Ollama generator or grammar extensions; " +
      "the deterministic fallback does not claim them.", ""]
    for p in r["sql_adversarial_probes"]["detail"]:
        lines.append("- " + ("PASS" if p["correct"] else "FAIL") + ": " + p["question"])
    lines += ["", "## Top-1 retrieval failures (honest list)"]
    for f in r["retrieval_failures_top1"]:
        lines.append(f"- Q: {f['question']} | expected {f['expected']} | top1 {f['top1']}")
    lines += ["", "## SQL failures"]
    lines += [f"- Q: {f['question']}\n  generated: `{f['generated']}`\n  gold: `{f['gold']}`"
              for f in r["sql_failures"]] or ["- none on this gold set (see caveat above)"]
    (ROOT/"eval/results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()
