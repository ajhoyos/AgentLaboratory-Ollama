# Run summary: results/runs/20261105-185908_wr_gemma_r1/paper0_lab1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Output cap | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| report writing | gemma4:31b | off | 21 | 0 | 0 | 0 | 0 | 0 | 20.6 min | 0 s | 9.7 min | 282,510 | 12,932 |
| report refinement | gemma4:31b | on | 3 | 0 | 0 | 0 | 0 | 0 | 3.3 min | 0 s | 3.3 min | 29,946 | 6,068 |
| **Total** | | | 24 | 0 | 0 | 0 | 0 | 0 | 23.9 min | 0 s | 12.9 min | 312,456 | 19,000 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Output cap counts review and scoring replies cut off at their max_tokens cap (inference.SCORING_MAX_TOKENS, thinking included; logged since the cap was added). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Paper sources (from sources.jsonl): retries after 429/503/timeouts, time slept between them, lookups that ran out of backoff budget, lookups skipped because the source had given up earlier in the run, and searches that failed otherwise:

| Subtask | Source | Retries | Backoff time | Gave up | Skipped | Errors |
|---|---|---|---|---|---|---|
| report writing | arxiv | 7 | 7.3 min | 0 | 0 | 0 |
| **Total** |  | 7 | 7.3 min | 0 | 0 | 0 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| report writing | 0.694 | 0.035 | 0.607 (sonnet-5-5) |
| report refinement | 0.121 | 0.006 | 0.006 (haiku-5-5) |
| **Total** | **0.815** | **0.041** | **0.613** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- In-loop best paper score (max over attempts, by the reward model; not comparable across scorers, 0-10): 6.36
- Report-refinement reviews (0-10): 3.41, 3.98, 3.30
