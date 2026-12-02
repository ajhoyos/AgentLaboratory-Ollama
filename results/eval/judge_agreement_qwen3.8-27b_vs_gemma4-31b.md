# Judge agreement: qwen3.8:27b vs gemma4:31b

A: `results/eval/lit_review_20261104-174752.csv`  
B: `results/eval/lit_review_20261105-145253.csv`

Scores: 0 unrelated, 1 related, 2 directly useful.

| Basis | Pairs | Exact | Within 1 | Cohen's kappa | Linear-weighted kappa |
|---|---|---|---|---|---|
| distinct papers | 20 | 60% | 100% | 0.37 | 0.47 |
| all CSV rows | 58 | 72% | 100% | 0.55 | 0.62 |

Confusion matrix (distinct papers; rows qwen3.8:27b, columns gemma4:31b):

| | B=0 | B=1 | B=2 |
|---|---|---|---|
| A=0 | 2 | 0 | 0 |
| A=1 | 2 | 4 | 4 |
| A=2 | 0 | 2 | 6 |

Mean score over distinct papers: qwen3.8:27b 1.30, gemma4:31b 1.30.

Disagreements (8 of 20 papers):

| Paper | Title | qwen3.8:27b | gemma4:31b | qwen3.8:27b reason | gemma4:31b reason |
|---|---|---|---|---|---|
| 2410.03595v1 |  | 2 | 1 | It provides a novel CoT reasoning framework (RoT) and error-localization/control mechanisms that can directly inform the design of reasoning/prompting techniques for MATH500. | The paper provides a theoretical framework for understanding and localizing errors in Chain-of-Thought reasoning, which could inspire novel, representation-based prompt engineering techniques to improve accuracy. |
| 2503.09567v5 |  | 1 | 2 | The paper provides useful background on long chain-of-thought reasoning, reflection, and overthinking, but it is a broad survey rather than a concrete method or MATH500-specific technique. | This survey provides a comprehensive taxonomy and analysis of Long Chain-of-Thought (Long CoT) and inference-time scaling, which are the primary mechanisms for solving complex math benchmarks like MATH500 and essential for identifying gaps to develop novel reasoning techniques. |
| 2505.24258 |  | 1 | 0 | The paper provides related background on LLM reasoning evaluation and sampling/majority-voting prompts, but it targets procedural data-flow reasoning rather than MATH500 math problem solving. | The paper focuses on data-flow reasoning in procedural texts (like recipes and travel routes), which is a different domain and problem set than the mathematical reasoning required for the MATH500 benchmark. |
| 2508.08940 |  | 1 | 2 | The paper is related background because it studies reasoning accuracy and efficiency on MATH500, but it focuses on RL-based length-controlled training rather than novel prompt engineering techniques. | The paper directly addresses the MATH500 benchmark and proposes a novel training strategy (Curriculum GRPO) to optimize reasoning traces, which is highly relevant for maximizing accuracy and efficiency on that specific dataset. |
| 2512.14332 |  | 2 | 1 | The paper directly evaluates a black-box reasoning-control method on MATH500 and offers step-monitoring/early-stopping techniques that can inform prompt and inference strategies for improving accuracy on the target questions. | Reason: While the paper focuses on token efficiency and early stopping rather than maximizing accuracy, it provides useful analysis of the types of reasoning steps (e.g., verification and reflection) that LRMs employ on the MATH500 benchmark. |
| 2602.06413v1 |  | 1 | 2 | The paper provides useful background on autoregressive reasoning instability and structured segmentation, but it does not directly address MATH500 or provide methods, baselines, or evaluation for the project. | The paper provides a theoretical basis for why long-horizon reasoning fails in LLMs and suggests that moving from linear autoregressive chains to discrete segmentation and graph-like structures (DAGs) is necessary for stability, which directly informs the design of novel reasoning techniques for com |
| 2603.00578 |  | 1 | 2 | The paper is related because it studies reasoning prompts and MATH500 performance, but its focus is efficiency and token reduction rather than maximizing accuracy on a small subset of test questions. | Reason: The paper directly evaluates performance on the MATH500 benchmark and explores the trade-off between reasoning length and accuracy, providing both a performance baseline and specific prompt-based reasoning modes that are highly relevant to the project's goal. |
| 2604.25926v1 |  | 1 | 0 | The paper is related background on mathematical reasoning benchmarks and LLM performance, but it focuses on a Portuguese dataset rather than MATH500 or prompt engineering techniques. | The paper focuses on creating and benchmarking a Portuguese-language mathematics dataset (MATH-PT), which is unrelated to developing reasoning or prompt engineering techniques for the MATH500 benchmark. |

## Effect on the literature-review conclusions

Condition means under each judge (`lit_review_20261104-174752.md` vs `lit_review_20261105-145253.md`):

| Condition | Precision, qwen3.8 / gemma4 | Directly useful, qwen3.8 / gemma4 |
|---|---|---|
| multi / gate on | 100% / 89% | 58% / 64% |
| multi / gate off | 100% / 100% | 100% / 60% |
| arxiv / gate on | 83% / 83% | 38% / 30% |
| arxiv / gate off | 73% / 67% | 0% / 0% |

Both judges agree that multi beats arxiv on usefulness. The gate's effect on usefulness under multi depends on the
judge: qwen3.8 favours gate off (100% vs 58%), gemma4 shows no difference (60% vs 64%). The case for gate off as the
default rests on completion (3/3 vs 2/3) and wall time (124 s vs 632 s), which do not depend on the judge.
The judges never differ by more than 1 point; most disagreements are 1 vs 2 (related vs directly useful).
