# Run summary: results/runs/20261015-175305_MATH_ollama_minimal/paper0_lab1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 5 | 0 | 0 | 0 | 0 | 20 s | ~38 s | 7 s | 15,380 | 372 |
| plan formulation | qwen3.8:27b | on | 1 | 0 | 0 | 0 | 0 | 26.5 min | ~9 s | 26.5 min | 1,204 | 8,843 |
| data preparation | qwen3-coder:latest | default | 3 | 0 | 0 | 0 | 0 | 17 s | ~12 s | 6 s | 15,240 | 126 |
| running experiments | qwen3-coder:latest | default | 13 | 0 | 0 | 0 | 0 | 44.0 min | ~856.5 min | 2.4 min | 104,386 | 10,479 |
| results interpretation | qwen3.8:27b | on | 1 | 0 | 0 | 0 | 0 | 2.8 min | ~4 s | 2.8 min | 7,305 | 7,222 |
| report writing | qwen3.8:27b | off | 27 | 0 | 7 | 9 | 0 | 14.1 min | ~23.4 min | 13.7 min | 423,056 | 27,850 |
| report refinement | qwen3.8:27b | on | 5 | 0 | 2 | 2 | 0 | 13.8 min | ~44 s | 13.8 min | 45,966 | 57,004 |
| **Total** | | | 55 | 0 | 9 | 11 | 0 | 101.9 min | ~881.7 min | 59.4 min | 612,537 | 111,896 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Experiment code (query_local), not in the API cost:

| Subtask | Calls | Model time | Tokens in | Tokens out |
|---|---|---|---|---|
| running experiments | 240 | 149.8 min | 75,416 | 294,693 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.034 | 0.002 | 0.000 (local) |
| plan formulation | 0.091 | 0.005 | 0.091 (sonnet-5-5) |
| data preparation | 0.032 | 0.002 | 0.000 (local) |
| running experiments | 0.314 | 0.016 | 0.000 (local) |
| results interpretation | 0.087 | 0.004 | 0.087 (sonnet-5-5) |
| report writing | 1.125 | 0.056 | 1.096 (sonnet-5-5) |
| report refinement | 0.662 | 0.033 | 0.033 (haiku-5-5) |
| **Total** | **2.344** | **0.117** | **1.306** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): 0.95
- Paper score (reviewer form, best report, 0-10): 4.00
- Report-refinement reviews (0-10): 4.34, 4.23, 4.34
