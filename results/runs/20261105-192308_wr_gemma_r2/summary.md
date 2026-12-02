# Run summary: results/runs/20261105-192308_wr_gemma_r2/paper0_lab1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Output cap | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| report writing | gemma4:31b | off | 22 | 0 | 0 | 0 | 0 | 0 | 10.4 min | 0 s | 9.8 min | 298,004 | 14,081 |
| report refinement | gemma4:31b | on | 4 | 0 | 1 | 1 | 0 | 0 | 3.9 min | 0 s | 3.9 min | 42,375 | 8,109 |
| **Total** | | | 26 | 0 | 1 | 1 | 0 | 0 | 14.3 min | 0 s | 13.8 min | 340,379 | 22,190 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Output cap counts review and scoring replies cut off at their max_tokens cap (inference.SCORING_MAX_TOKENS, thinking included; logged since the cap was added). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| report writing | 0.737 | 0.037 | 0.648 (sonnet-5-5) |
| report refinement | 0.166 | 0.008 | 0.008 (haiku-5-5) |
| **Total** | **0.903** | **0.045** | **0.656** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- In-loop best paper score (max over attempts, by the reward model; not comparable across scorers, 0-10): 5.34
- Report-refinement reviews (0-10): 3.52, 3.07, 2.84
