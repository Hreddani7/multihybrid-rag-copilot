# Evaluation results (critical)

Gold set: 80 questions (30 DOC / 30 SQL / 20 HYBRID), 36 chunks, embedder: `tfidf-svd`.

## Retrieval (document + hybrid questions, doc-level relevance)

| Mode | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|
| bm25 | 1.0 | 0.883 | 0.893 |
| dense | 1.0 | 0.927 | 0.915 |
| hybrid | 1.0 | 0.927 | 0.921 |
| hybrid_rerank | 1.0 | 0.94 | 0.93 |

## Tuning grid winner: rrf_k=10, dense_w=1, bm25_w=0.5 (Recall@5 1.0, MRR 0.94).
Warning: 36 chunks is tiny; the winner is indicative, not a general law. Re-tune on a larger corpus before claiming optimality.

## Router accuracy: 0.988 (79/80)
Confusion: `{'DOC->DOC': 29, 'DOC->HYBRID': 1, 'SQL->SQL': 30, 'HYBRID->HYBRID': 20}`

## SQL execution accuracy: 1.0 (50/50)
Caveat: without Ollama this measures the deterministic generator on in-scope phrasings. With Ollama/qwen2.5 the generator changes; re-run eval.

## Agent: hybrid success 16/20, latency p50 13.1 ms / p95 79.7 ms (fallback engines, warm index).

## Confidence: xgboost, holdout accuracy 0.926, positive rate 0.912.
Small-n calibration: treat the score as a ranking signal, not a probability.

## Abstention on out-of-domain probes: `{'What is the capital of Japan?': True, 'How do I bake bread at home?': True, 'Who won the football match yesterday?': True, 'Explain quantum entanglement simply': True, 'What is the weather in Paris tomorrow?': True}`

## Adversarial SQL probes (unseen phrasings): 6/10 correct. Growth/share/join/margin questions need the Ollama generator or grammar extensions; the deterministic fallback does not claim them.

- PASS: What was revenue growth from 2024 to 2025 in percent?
- PASS: What share of 2025 revenue came from Casablanca?
- PASS: Revenue weighted by product risk weight in 2025
- PASS: Total revenue excluding Insurance in 2025
- PASS: Monthly Lending revenue trend in Casablanca during 2025
- PASS: Which channel has the best profit margin in 2025?
- FAIL: Cumulative revenue by month in 2025
- FAIL: Which region had the second highest revenue in 2025?
- FAIL: Revenue per unit by product in 2025
- FAIL: Compare Lending revenue in Q3 2025 versus Q2 2025

## Top-1 retrieval failures (honest list)
- Q: What drives Payments growth according to the strategy? | expected ['payments_strategy.md'] | top1 2024_annual_summary.md
- Q: Which insurance products are distributed through branches? | expected ['insurance_note.md'] | top1 digital_channels.md
- Q: What drives Payments growth, and what was Payments revenue by region in 2025? | expected ['payments_strategy.md'] | top1 2024_annual_summary.md
- Q: Which segment drives Lending, and what is Lending revenue by region in 2025? | expected ['customer_segments.md'] | top1 q3_2025_review.md
- Q: According to our documents, what drives Payments growth, and what was Payments revenue by region in 2025? | expected ['payments_strategy.md'] | top1 2024_annual_summary.md
- Q: According to our documents, which segment drives Lending, and what is Lending revenue by region in 2025? | expected ['customer_segments.md'] | top1 q3_2025_review.md

## SQL failures
- none on this gold set (see caveat above)
