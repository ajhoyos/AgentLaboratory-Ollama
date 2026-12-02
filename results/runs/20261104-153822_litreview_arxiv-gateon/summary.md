# Run summary: results/runs/20261104-153822_litreview_arxiv-gateon/r1

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 51 | 0 | 0 | 0 | 0 | 11.2 min | 0 s | 10.3 min | 790,848 | 6,711 |
| **Total** | | | 51 | 0 | 0 | 0 | 0 | 11.2 min | 0 s | 10.3 min | 790,848 | 6,711 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: arxiv 17
- FULL_TEXT by source: arXiv 6
- ADD_PAPER: 17 attempts, 4 added, rejected: duplicate 5, unrelated 8, failed (bad ID / no text): 0
- Added without a RELATED verdict: gate exhausted (8 rejections) 2
- Added papers by text source: None 4
  - 2410.03595v1  [None]: This paper introduces a novel Hopfieldian view of cognition to understand Chain-of-Thought reasoning, which directly relates to the MATH500 benchmark's requirement for multi-step logical deduction. The proposed Representation-of-Thought (RoT) framework enhances robustness and interpretability of CoT
  - 2604.14140v1  [None]: This paper introduces LongCoT, a benchmark specifically designed to measure long-horizon chain-of-thought reasoning capabilities, which directly relates to the multi-step nature of MATH500 questions. The benchmark's focus on identifying reasoning limitations in frontier models could inform the devel
  - 2504.16021v1  [None]: This paper introduces a context-aware cognitive augmentation framework that adapts interventions based on multimodal behavioral cues, which could inspire novel stability techniques for multi-step mathematical reasoning. The concept of maintaining cognitive flow during complex reasoning tasks directl
  - 2502.13141v2  [None]: This paper presents UniGuardian, a unified defense mechanism for detecting prompt injection, backdoor attacks, and adversarial attacks in LLMs. Since the MATH500 benchmark involves complex mathematical reasoning that could be susceptible to such attacks, understanding how to defend against prompt in

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 1.649 | 0.082 | 0.000 (local) |
| **Total** | **1.649** | **0.082** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

From the log: 0 'Inference Exception' lines.
- Experiment score (mle-solver reward, 0-1): none
- Paper score (reviewer form, best report, 0-10): none
- Report-refinement reviews (0-10): none

# Run summary: results/runs/20261104-153822_litreview_arxiv-gateon/r2

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 48 | 0 | 0 | 0 | 0 | 6.2 min | 0 s | 5.3 min | 464,832 | 7,327 |
| **Total** | | | 48 | 0 | 0 | 0 | 0 | 6.2 min | 0 s | 5.3 min | 464,832 | 7,327 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: arxiv 11
- FULL_TEXT by source: arXiv 3
- ADD_PAPER: 23 attempts, 5 added, rejected: duplicate 10, unrelated 8, failed (bad ID / no text): 0
- Added without a RELATED verdict: gate exhausted (8 rejections) 2
- Added papers by text source: None 5
  - 2604.14140v1  [None]: This paper introduces LongCoT, a benchmark for measuring long-horizon chain-of-thought reasoning capabilities, which directly relates to the MATH500 benchmark's requirement for sustained accurate reasoning over multiple steps. The insights from LongCoT's methodology could inform novel prompt enginee
  - 2410.03595v1  [None]: This paper presents a Hopfieldian view of chain-of-thought reasoning and introduces the Representation-of-Thought (RoT) framework, which leverages low-dimensional representation spaces to enhance robustness and interpretability of CoT reasoning. This approach directly informs techniques for preventi
  - 2601.03559v2  [None]: This paper proposes DiffCoT, a diffusion-styled chain-of-thought framework that reformulates reasoning as an iterative denoising process with retrospective correction capabilities. This approach directly addresses error accumulation in multi-step mathematical problem solving by enabling correction o
  - 2604.26615v1  [None]: This paper presents an AI-native TDD framework that operationalizes structured development principles into prompt-level governance mechanisms, which can inform novel prompt engineering techniques for the MATH500 benchmark by introducing bounded repair loops and validation gates that prevent error pr
  - 2503.09567v5  [None]: This paper provides a comprehensive survey of long chain-of-thought reasoning, including key characteristics like deep reasoning, extensive exploration, and feasible reflection that are crucial for maintaining accuracy across multiple steps in the MATH500 benchmark. Understanding these characteristi

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 1.003 | 0.050 | 0.000 (local) |
| **Total** | **1.003** | **0.050** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.

# Run summary: results/runs/20261104-153822_litreview_arxiv-gateon/r3

| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Wall time | Human wait | Model time | Tokens in | Tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| literature review | qwen3-coder:latest | default | 50 | 0 | 0 | 0 | 0 | 9.8 min | 0 s | 8.0 min | 662,232 | 6,538 |
| **Total** | | | 50 | 0 | 0 | 0 | 0 | 9.8 min | 0 s | 8.0 min | 662,232 | 6,538 |

Ctx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since the truncation check was added; older runs show 0). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in parallel threads, so their model time can exceed wall time.

Literature review (lit_review.jsonl):

- SUMMARY searches by source: arxiv 17
- FULL_TEXT by source: arXiv 5
- ADD_PAPER: 18 attempts, 4 added, rejected: duplicate 9, unrelated 5, failed (bad ID / no text): 0
- Added papers by text source: None 4
  - 2604.14140v1  [None]: This paper introduces LongCoT, a benchmark specifically designed to measure long-horizon chain-of-thought reasoning capabilities by requiring models to navigate graphs of interdependent steps spanning tens to hundreds of thousands of reasoning tokens. The benchmark reveals that even top-performing m
  - 2410.03595v1  [None]: This paper introduces the Representation-of-Thought (RoT) framework that leverages Hopfieldian cognitive neuroscience to enhance CoT reasoning robustness and interpretability. This is highly relevant for MATH500 as it provides a novel method for maintaining accurate reasoning chains through manipula
  - 2602.06413v1  [None]: This paper identifies fundamental stability limits in autoregressive reasoning, showing that decision advantage decays exponentially with execution length due to cumulative noise accumulation. This directly informs novel prompt engineering techniques for MATH500 by establishing that long-horizon mat
  - 2601.03559v2  [None]: This paper introduces DiffCoT, a diffusion-styled chain-of-thought framework that reformulates CoT reasoning as an iterative denoising process with retrospective correction capabilities. This approach directly addresses error accumulation in long mathematical reasoning chains by enabling unified gen

Estimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):

| Subtask | all Sonnet 5.5 | all Haiku 5.5 | hybrid (2.7) |
|---|---|---|---|
| literature review | 1.390 | 0.069 | 0.000 (local) |
| **Total** | **1.390** | **0.069** | **0.000** |

Prices (USD per MTok in/out): claude-sonnet-5-5 2.0/10.0, claude-haiku-5-5 0.1/0.5. Hybrid scores papers and reviews with claude-haiku-5-5. Edit PRICES / HYBRID_PLAN at the top of this script.
