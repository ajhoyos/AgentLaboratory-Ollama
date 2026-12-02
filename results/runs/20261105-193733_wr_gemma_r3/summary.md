# Run summary: results/runs/20261105-193733_wr_gemma_r3/paper0_lab1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Output cap | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| report writing | gemma4:31b | off | 22 | 0 | 0 | 0 | 0 | 0 | 10.7 min | 0 s | 10.3 min | 301,340 | 14,686 |
| report refinement | gemma4:31b | on | 3 | 0 | 0 | 0 | 0 | 0 | 3.5 min | 0 s | 3.5 min | 32,694 | 6,635 |
| **Total** | | | 25 | 0 | 0 | 0 | 0 | 0 | 14.2 min | 0 s | 13.8 min | 334,034 | 21,321 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Output cap counts review and scoring replies cut off at their max_tokens cap (inference.SCORING_MAX_TOKENS, thinking included; logged since the cap was added). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| report writing | 0.750 | 0.037 | 0.657 (sonnet-5-5) |
| report refinement | 0.132 | 0.007 | 0.007 (haiku-5-5) |
| **Total** | **0.881** | **0.044** | **0.663** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- In-loop best paper score (max over attempts, by the reward model; not comparable across scorers, 0-10): 5.57
- Report-refinement reviews (0-10): 3.41, 2.84, 3.41
