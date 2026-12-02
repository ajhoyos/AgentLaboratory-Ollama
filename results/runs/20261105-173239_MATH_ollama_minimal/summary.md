# Run summary: results/runs/20261105-173239_MATH_ollama_minimal/paper0_lab1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Output cap | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 7 | 0 | 0 | 0 | 0 | 0 | 78 s | 0 s | 78 s | 87,453 | 664 |
| plan formulation | qwen3.8:27b | on | 1 | 0 | 0 | 0 | 0 | 0 | 3.5 min | 0 s | 3.5 min | 1,559 | 8,355 |
| data preparation | qwen3-coder:latest | default | 1 | 0 | 0 | 0 | 0 | 0 | 11 s | 0 s | 9 s | 5,396 | 114 |
| running experiments | qwen3-coder:latest | default | 12 | 0 | 0 | 0 | 0 | 0 | 12.2 min | 0 s | 116 s | 85,942 | 8,277 |
| results interpretation | qwen3.8:27b | on | 1 | 0 | 0 | 0 | 0 | 0 | 3.4 min | 0 s | 3.4 min | 6,941 | 7,806 |
| **Total** | | | 22 | 0 | 0 | 0 | 0 | 0 | 20.6 min | 0 s | 10.3 min | 187,291 | 25,216 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Output cap counts review and scoring replies cut off at their max_tokens cap (inference.SCORING_MAX_TOKENS, thinking included; logged since the cap was added). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Experiment code (query_local), not in the API cost:

| Subtask | Calls | Model time | Tokens in | Tokens out |
|---|---|---|---|---|
| running experiments | 30 | 5.8 min | 5,974 | 11,080 |

Literature review (lit_review.jsonl):

- SUMMARY searches by source: s2 2
- FULL_TEXT by source: arXiv 2
- ADD_PAPER: 3 attempts, 2 added, rejected: none, failed (bad ID / no text): 1
- Added papers by text source: arXiv 2
  - 2506.10446  [arXiv]: (no relevance line)
  - 2512.14332  [arXiv]: (no relevance line)

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.182 | 0.009 | 0.000 (local) |
| plan formulation | 0.087 | 0.004 | 0.087 (sonnet-5-5) |
| data preparation | 0.012 | 0.001 | 0.000 (local) |
| running experiments | 0.255 | 0.013 | 0.000 (local) |
| results interpretation | 0.092 | 0.005 | 0.092 (sonnet-5-5) |
| **Total** | **0.627** | **0.031** | **0.179** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): 0.35
- In-loop best paper score (max over attempts, by the reward model; not comparable across scorers, 0-10): none
- Report-refinement reviews (0-10): none
