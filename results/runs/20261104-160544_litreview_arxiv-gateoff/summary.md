# Run summary: results/runs/20261104-160544_litreview_arxiv-gateoff/r1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 11 | 0 | 0 | 0 | 0 | 82 s | 0 s | 81 s | 125,218 | 965 |
| **Total** | | | 11 | 0 | 0 | 0 | 0 | 82 s | 0 s | 81 s | 125,218 | 965 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: arxiv 3
- FULL_TEXT by source: arXiv 3
- ADD_PAPER: 5 attempts, 5 added, rejected: none, failed (bad ID / no text): 0
- Added papers by text source: None 5
  - 2504.16021v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)
  - 2504.16021v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.260 | 0.013 | 0.000 (local) |
| **Total** | **0.260** | **0.013** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- Paper score (reviewer form, best report, 0-10): none
- Report-refinement reviews (0-10): none

# Run summary: results/runs/20261104-160544_litreview_arxiv-gateoff/r2

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 12 | 0 | 0 | 0 | 0 | 119 s | 0 s | 109 s | 160,884 | 1,147 |
| **Total** | | | 12 | 0 | 0 | 0 | 0 | 119 s | 0 s | 109 s | 160,884 | 1,147 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: arxiv 4
- FULL_TEXT by source: arXiv 3
- ADD_PAPER: 5 attempts, 5 added, rejected: none, failed (bad ID / no text): 0
- Added papers by text source: None 5
  - 2309.02144v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)
  - 2604.25926v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.333 | 0.017 | 0.000 (local) |
| **Total** | **0.333** | **0.017** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

# Run summary: results/runs/20261104-160544_litreview_arxiv-gateoff/r3

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 12 | 0 | 0 | 0 | 0 | 84 s | 0 s | 75 s | 124,049 | 1,041 |
| **Total** | | | 12 | 0 | 0 | 0 | 0 | 84 s | 0 s | 75 s | 124,049 | 1,041 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: arxiv 5
- FULL_TEXT by source: arXiv 2
- ADD_PAPER: 5 attempts, 5 added, rejected: none, failed (bad ID / no text): 0
- Added papers by text source: None 5
  - 2309.02144v1  [None]: (no relevance line)
  - 2504.16021v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)
  - 2504.16021v1  [None]: (no relevance line)
  - 2604.14140v1  [None]: (no relevance line)

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.259 | 0.013 | 0.000 (local) |
| **Total** | **0.259** | **0.013** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.
