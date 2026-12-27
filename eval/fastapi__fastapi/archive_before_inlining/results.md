# Eval results — fastapi/fastapi

48 synthetic questions (see `eval/fastapi__fastapi/questions.jsonl`). hit@5 = gold source doc in the top 5 results (recomputed from each stored rank, so results saved with a larger cutoff stay comparable); MRR = mean reciprocal rank of the gold doc. Answer correctness is judged by `openai:gpt-6-luna` (the model that also writes the answers, so treat as noisy; run `calibrate`/`agreement` against hand grades). Blank answer columns mean that variant was run retrieval-only.

| variant | hit@5 | MRR | answer correct | false refusals | refuses unanswerable | tokens/q | s/q |
|---|---|---|---|---|---|---|---|
| dense | 95% (38/40) | 0.81 | n/a | n/a | n/a | n/a | 2.6 |
| hybrid | 92% (37/40) | 0.79 | n/a | n/a | n/a | n/a | 2.5 |
| rerank | 98% (39/40) | 0.83 | n/a | n/a | n/a | n/a | 4.8 |
| agent | 98% (39/40) | 0.83 | 78% (31/40) | 12% (5/40) | 100% (8/8) | 4222 | 26.7 |

Agent: gold doc in retrieved pool 100% (40/40); first tool was `search_docs` 100% (48/48); verified 73% (35/48); mean rewrites 0.35.
