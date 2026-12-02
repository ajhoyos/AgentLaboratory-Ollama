# Run summary: results/runs/20261104-150022_litreview_multi-gateon/r1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 50 | 0 | 0 | 0 | 0 | 15.7 min | 0 s | 9.3 min | 711,638 | 6,537 |
| **Total** | | | 50 | 0 | 0 | 0 | 0 | 15.7 min | 0 s | 9.3 min | 711,638 | 6,537 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: s2 18
- FULL_TEXT by source: arXiv 2
- ADD_PAPER: 20 attempts, 5 added, rejected: duplicate 10, unrelated 5, failed (bad ID / no text): 0
- Added papers by text source: arXiv 5
  - 2506.10446  [arXiv]: This paper directly addresses improving reasoning efficiency on benchmarks like MATH500 by using a powered length penalty to balance conciseness and accuracy, which aligns with maximizing performance on the first 20 questions.
  - 2512.05105  [arXiv]: This paper presents Semantic Soft Bootstrapping, a novel self-distillation technique that improves chain-of-thought reasoning in LLMs without reinforcement learning. The method was tested on MATH500 and AIME2024 benchmarks, showing significant accuracy improvements (10.6% on MATH500). This approach 
  - 2603.00578  [arXiv]: This paper introduces Draft-Thinking, a framework that learns efficient reasoning by creating model-adapted draft chain-of-thought prompts. The method specifically targets reducing token usage in long reasoning chains while maintaining accuracy, which directly relates to optimizing performance on th
  - 2510.19669  [arXiv]: This paper introduces DiffAdapt, a difficulty-adaptive reasoning framework that dynamically adjusts prompt length and inference strategies based on problem difficulty detected through entropy analysis of token probabilities. This directly addresses the need for adaptive prompt engineering on MATH500
  - 2603.22016  [arXiv]: This paper introduces ROM (Real-time Overthinking Mitigation), a technique that detects and intervenes in redundant reasoning processes during LLM inference, directly addressing the need to optimize reasoning length for early MATH500 questions where overthinking wastes computational resources withou

Paper sources (from sources.jsonl): retries after 429/503/timeouts, time slept between them, lookups that ran out of backoff budget, lookups skipped because the source had given up earlier in the run, and searches that failed otherwise:

| Subtask | Source | Retries | Backoff time | Gave up | Skipped | Errors |
|---|---|---|---|---|---|---|
| literature review | s2 | 17 | 5.8 min | 0 | 0 | 0 |
| **Total** |  | 17 | 5.8 min | 0 | 0 | 0 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 1.489 | 0.074 | 0.000 (local) |
| **Total** | **1.489** | **0.074** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- Paper score (reviewer form, best report, 0-10): none
- Report-refinement reviews (0-10): none

# Run summary: results/runs/20261104-150022_litreview_multi-gateon/r2

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 24 | 0 | 0 | 0 | 0 | 3.3 min | 0 s | 2.7 min | 273,177 | 3,044 |
| **Total** | | | 24 | 0 | 0 | 0 | 0 | 3.3 min | 0 s | 2.7 min | 273,177 | 3,044 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: s2 7
- FULL_TEXT by source: arXiv 2
- ADD_PAPER: 9 attempts, 5 added, rejected: duplicate 3, unrelated 1, failed (bad ID / no text): 0
- Added papers by text source: arXiv 5
  - 2506.10446  [arXiv]: This paper directly addresses improving reasoning efficiency on benchmarks like MATH500 by using a powered length penalty to balance conciseness and accuracy, which aligns with maximizing performance on the first 20 questions of MATH500.
  - 2512.14332  [arXiv]: This paper introduces Step-Tagging Early-Stopping (ST-ES), a novel framework that monitors reasoning steps in real-time and uses step-type counts for early stopping, achieving 20-50% token reduction on MATH500 while maintaining accuracy. This directly relates to maximizing performance on the first 2
  - 2507.06573  [arXiv]: This paper introduces LPPO (Learning-Progress and Prefix-guided Optimization), a framework that focuses on leveraging small sets of high-quality demonstrations for progressive optimization in LLM reasoning, which is novel and directly relevant to maximizing performance on the first 20 MATH500 questi
  - 2507.03704  [arXiv]: This paper presents a novel approach for controlling thinking speed in reasoning models, enabling fast processing of easy steps and deeper analysis for complex reasoning - directly relevant to optimizing performance on the first 20 MATH500 questions by dynamically adjusting computational resources b
  - 2508.08940  [arXiv]: This paper proposes a novel curriculum learning strategy for length-controlled reasoning using Group Relative Policy Optimization (GRPO), which starts with generous token budgets and gradually tightens them over training to encourage models to first discover effective solution strategies and then di

Paper sources (from sources.jsonl): retries after 429/503/timeouts, time slept between them, lookups that ran out of backoff budget, lookups skipped because the source had given up earlier in the run, and searches that failed otherwise:

| Subtask | Source | Retries | Backoff time | Gave up | Skipped | Errors |
|---|---|---|---|---|---|---|
| literature review | s2 | 2 | 20 s | 0 | 0 | 0 |
| **Total** |  | 2 | 20 s | 0 | 0 | 0 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 0.577 | 0.029 | 0.000 (local) |
| **Total** | **0.577** | **0.029** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

# Run summary: results/runs/20261104-150022_litreview_multi-gateon/r3

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 51 | 0 | 0 | 0 | 0 | 12.7 min | 0 s | 10.9 min | 824,534 | 7,088 |
| **Total** | | | 51 | 0 | 0 | 0 | 0 | 12.7 min | 0 s | 10.9 min | 824,534 | 7,088 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: arxiv 3, s2 12
- FULL_TEXT by source: arXiv 6
- ADD_PAPER: 19 attempts, 3 added, rejected: duplicate 8, unrelated 8, failed (bad ID / no text): 0
- Added without a RELATED verdict: gate exhausted (8 rejections) 1
- Added papers by text source: arXiv 3
  - 2506.10446  [arXiv]: This paper directly addresses the challenge of optimizing reasoning efficiency for mathematical benchmarks like MATH500, proposing a powered length penalty method that adapts reasoning depth based on problem difficulty. It provides experimental validation on MATH500 and other datasets, making it hig
  - 2507.06573  [arXiv]: This paper presents LPPO (Learning-Progress and Prefix-guided Optimization), a novel sample-centric framework for RLVR that combines dynamic learning-progress weighting with prefix-guided sampling to maximize the utility of high-quality training samples. While not directly targeting MATH500's first 
  - 2505.24258  [arXiv]: This paper introduces FABLE, a benchmark for evaluating data-flow reasoning in large language models using procedural text. While not directly about MATH500 or mathematical reasoning, the work demonstrates how to systematically evaluate and improve reasoning capabilities through structured benchmark

Paper sources (from sources.jsonl): retries after 429/503/timeouts, time slept between them, lookups that ran out of backoff budget, lookups skipped because the source had given up earlier in the run, and searches that failed otherwise:

| Subtask | Source | Retries | Backoff time | Gave up | Skipped | Errors |
|---|---|---|---|---|---|---|
| literature review | s2 | 6 | 70 s | 0 | 0 | 0 |
| **Total** |  | 6 | 70 s | 0 | 0 | 0 |

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 1.720 | 0.086 | 0.000 (local) |
| **Total** | **1.720** | **0.086** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.
