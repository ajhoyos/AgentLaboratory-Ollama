# Run summary: results/runs/20261104-153204_litreview_multi-gateoff/r1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 11 | 0 | 0 | 0 | 0 | 109 s | 0 s | 96 s | 137,492 | 1,215 |
| **Total** | | | 11 | 0 | 0 | 0 | 0 | 109 s | 0 s | 96 s | 137,492 | 1,215 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: s2 4
- FULL_TEXT by source: arXiv 2
- ADD_PAPER: 5 attempts, 5 added, rejected: none, failed (bad ID / no text): 0
- Added papers by text source: arXiv 5
  - 2506.10446  [arXiv]: (no relevance line)
  - 2512.14332  [arXiv]: (no relevance line)
  - 2506.10446  [arXiv]: (no relevance line)
  - 2512.14332  [arXiv]: (no relevance line)
  - 2512.14332  [arXiv]: (no relevance line)

Paper sources (from sources.jsonl): retries after 429/503/timeouts, time slept between them, lookups that ran out of backoff budget, lookups skipped because the source had given up earlier in the run, and searches that failed otherwise:

| Subtask | Source | Retries | Backoff time | Gave up | Skipped | Errors |
|---|---|---|---|---|---|---|
| literature review | s2 | 1 | 10 s | 0 | 0 | 0 |
| **Total** |  | 1 | 10 s | 0 | 0 | 0 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.287 | 0.014 | 0.000 (local) |
| **Total** | **0.287** | **0.014** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- Paper score (reviewer form, best report, 0-10): none
- Report-refinement reviews (0-10): none

# Run summary: results/runs/20261104-153204_litreview_multi-gateoff/r2

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 12 | 0 | 0 | 0 | 0 | 119 s | 0 s | 106 s | 168,271 | 1,207 |
| **Total** | | | 12 | 0 | 0 | 0 | 0 | 119 s | 0 s | 106 s | 168,271 | 1,207 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: s2 5
- FULL_TEXT by source: arXiv 2
- ADD_PAPER: 5 attempts, 5 added, rejected: none, failed (bad ID / no text): 0
- Added papers by text source: arXiv 5
  - 2506.10446  [arXiv]: (no relevance line)
  - 2506.10446  [arXiv]: (no relevance line)
  - 2506.10446  [arXiv]: (no relevance line)
  - 2506.10446  [arXiv]: (no relevance line)
  - 2506.10446  [arXiv]: (no relevance line)

Paper sources (from sources.jsonl): retries after 429/503/timeouts, time slept between them, lookups that ran out of backoff budget, lookups skipped because the source had given up earlier in the run, and searches that failed otherwise:

| Subtask | Source | Retries | Backoff time | Gave up | Skipped | Errors |
|---|---|---|---|---|---|---|
| literature review | s2 | 1 | 10 s | 0 | 0 | 0 |
| **Total** |  | 1 | 10 s | 0 | 0 | 0 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.349 | 0.017 | 0.000 (local) |
| **Total** | **0.349** | **0.017** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

# Run summary: results/runs/20261104-153204_litreview_multi-gateoff/r3

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 12 | 0 | 0 | 0 | 0 | 2.4 min | 0 s | 2.4 min | 204,281 | 1,134 |
| **Total** | | | 12 | 0 | 0 | 0 | 0 | 2.4 min | 0 s | 2.4 min | 204,281 | 1,134 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: s2 4
- FULL_TEXT by source: arXiv 3
- ADD_PAPER: 5 attempts, 5 added, rejected: none, failed (bad ID / no text): 0
- Added papers by text source: arXiv 5
  - 2506.10446  [arXiv]: (no relevance line)
  - 2512.14332  [arXiv]: (no relevance line)
  - 2506.10446  [arXiv]: (no relevance line)
  - 2512.14332  [arXiv]: (no relevance line)
  - 2512.14332  [arXiv]: (no relevance line)

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.420 | 0.021 | 0.000 (local) |
| **Total** | **0.420** | **0.021** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.
