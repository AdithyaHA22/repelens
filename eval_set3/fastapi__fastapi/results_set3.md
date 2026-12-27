# Eval results — fastapi/fastapi

48 synthetic questions (see `eval_set3/fastapi__fastapi/questions.jsonl`). hit@5 = gold source doc in the top 5 results (recomputed from each stored rank, so results saved with a larger cutoff stay comparable); MRR = mean reciprocal rank of the gold doc. Answer correctness is judged by `ollama:qwen3:8b` (a different model from the one that writes the answers; run `calibrate`/`agreement` against hand grades). Blank answer columns mean that variant was run retrieval-only.

| variant | hit@5 | MRR | answer correct | false refusals | refuses unanswerable | tokens/q | s/q |
|---|---|---|---|---|---|---|---|
| dense | 100% (40/40) | 0.91 | n/a | n/a | n/a | n/a | 2.9 |
| hybrid | 95% (38/40) | 0.87 | n/a | n/a | n/a | n/a | 2.8 |
| rerank | 98% (39/40) | 0.91 | n/a | n/a | n/a | n/a | 4.7 |
| agent | 100% (40/40) | 0.91 | 92% (37/40) | 8% (3/40) | 100% (8/8) | 5508 | 25.7 |

Agent: gold doc in retrieved pool 100% (40/40); first tool was `search_docs` 100% (48/48); verified 77% (37/48); mean rewrites 0.42.
