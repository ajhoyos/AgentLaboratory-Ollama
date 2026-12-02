# Run summary: results/runs/20261016-113532_MATH_ollama_minimal/paper0_lab1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 5 | 0 | 0 | 0 | 0 | 118 s | 0 s | 23 s | 26,015 | 446 |
| plan formulation | qwen3.8:27b | on | 1 | 0 | 0 | 0 | 0 | 107 s | 0 s | 107 s | 1,380 | 4,167 |
| data preparation | qwen3-coder:latest | default | 13 | 0 | 0 | 0 | 0 | 63 s | 0 s | 35 s | 75,604 | 1,278 |
| running experiments | qwen3-coder:latest | default | 10 | 0 | 0 | 0 | 0 | 26.8 min | 0 s | 75 s | 73,080 | 4,314 |
| results interpretation | qwen3.8:27b | on | 1 | 0 | 0 | 0 | 0 | 4.7 min | 0 s | 4.7 min | 5,636 | 11,003 |
| report writing | qwen3.8:27b | off | 25 | 0 | 5 | 6 | 0 | 15.6 min | 0 s | 10.7 min | 339,320 | 23,519 |
| report refinement | qwen3.8:27b | on | 3 | 0 | 0 | 0 | 0 | 7.1 min | 0 s | 7.1 min | 32,594 | 21,058 |
| **Total** | | | 58 | 0 | 5 | 6 | 0 | 59.0 min | 0 s | 26.5 min | 553,629 | 65,785 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Experiment code (query_local), not in the API cost:

| Subtask | Calls | Model time | Tokens in | Tokens out |
|---|---|---|---|---|
| running experiments | 200 | 93.6 min | 32,740 | 187,713 |

Paper sources (from arxiv.jsonl + run.log): retries after 429/503/timeouts, time slept between them, lookups that ran out of backoff budget, and searches that failed otherwise:

| Subtask | Source | Retries | Backoff time | Gave up | Errors |
|---|---|---|---|---|---|
| report writing | arxiv | 31 | 38.3 min | 1 | 0 |
| **Total** |  | 31 | 38.3 min | 1 | 0 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.056 | 0.003 | 0.000 (local) |
| plan formulation | 0.044 | 0.002 | 0.044 (sonnet-5-5) |
| data preparation | 0.164 | 0.008 | 0.000 (local) |
| running experiments | 0.189 | 0.009 | 0.000 (local) |
| results interpretation | 0.121 | 0.006 | 0.121 (sonnet-5-5) |
| report writing | 0.914 | 0.046 | 0.817 (sonnet-5-5) |
| report refinement | 0.276 | 0.014 | 0.014 (haiku-5-5) |
| **Total** | **1.765** | **0.088** | **0.997** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): 0.85
- Paper score (reviewer form, best report, 0-10): 3.32
- Report-refinement reviews (0-10): 4.45, 3.55, 4.11
