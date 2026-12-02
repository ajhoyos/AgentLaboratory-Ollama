# Run summary: results/runs/20261105-180946_wr_qwen_r2/paper0_lab1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Output cap | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| report writing | qwen3.8:27b | off | 24 | 0 | 3 | 5 | 0 | 0 | 11.6 min | 0 s | 11.4 min | 355,390 | 24,177 |
| report refinement | qwen3.8:27b | on | 3 | 0 | 0 | 0 | 0 | 0 | 4.8 min | 0 s | 4.8 min | 35,618 | 11,821 |
| **Total** | | | 27 | 0 | 3 | 5 | 0 | 0 | 16.4 min | 0 s | 16.2 min | 391,008 | 35,998 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Output cap counts review and scoring replies cut off at their max_tokens cap (inference.SCORING_MAX_TOKENS, thinking included; logged since the cap was added). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| report writing | 0.953 | 0.048 | 0.841 (sonnet-5-5) |
| report refinement | 0.189 | 0.009 | 0.009 (haiku-5-5) |
| **Total** | **1.142** | **0.057** | **0.851** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- In-loop best paper score (max over attempts, by the reward model; not comparable across scorers, 0-10): 3.30
- Report-refinement reviews (0-10): 3.77, 2.98, 4.23
