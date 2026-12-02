# AgentLaboratory-Ollama: results

All numbers below come from files in this repository. They were measured on one 32 GB GPU (Radeon AI Pro R9700) with Ollama,
using the MATH example (`experiment_configs/MATH_ollama_minimal.yaml`, 20 MATH-500 questions). The samples are
small (1–3 runs per condition), so treat the numbers as descriptive, not as significance tests.

## 1. Format compliance

Source: [results/compliance/README.md](results/compliance/README.md); toy task `scripts/toy_task.py`.

13 prompt cases cover every agent and solver command format (PhD/Postdoc dialogue, ML/SW engineer, MLESolver, PaperSolver,
reviewer JSON, MLE reward SCORE). Each case runs 5 times per model, which makes 65 prompts.

| Model | Thinking | First-try passes (of 65) | Repair calls | Total model time |
|---|---|---|---|---|
| qwen3-coder:latest | model default (none) | 65 | 0 | 5.7 min |
| qwen3:14b | model default | 62 | 3 | 56.5 min |
| qwen3.8:27b | on | 65 | 0 | 32.0 min |
| qwen3.8:27b | off | 65 | 0 | 11.0 min |
| gemma4:31b | on | 65 | 0 | 28.0 min |
| gemma4:31b | off | 65 | 0 | 10.1 min |

Every model passes all 65 prompts after at most one repair call. gpt-oss:20b was dropped after an earlier run with the
superseded prompts (`results/compliance/2026-10-14_three-models/`).

## 2. Literature review

Sources: [results/eval/lit_review_20261104-174752.md](results/eval/lit_review_20261104-174752.md) (judge qwen3.8:27b),
[results/eval/lit_review_20261105-145253.md](results/eval/lit_review_20261105-145253.md) (judge gemma4:31b).

The setup is 3 reviews per condition. `multi` searches Semantic Scholar first with arXiv as fallback; `arxiv` is the
upstream behaviour. The gate is the optional relevance check before a paper is added. Precision is the share of added
papers scored ≥ 1 (related); "directly useful" is the share scored 2.

| Condition | Completed | Precision, qwen3.8 / gemma4 | Directly useful, qwen3.8 / gemma4 | Wall time |
|---|---|---|---|---|
| multi / gate off (default) | 3/3 | 100% / 100% | 100% / 60% | 124 s |
| multi / gate on | 2/3 | 100% / 89% | 58% / 64% | 632 s |
| arxiv / gate off | 3/3 | 73% / 67% | 0% / 0% | 95 s |
| arxiv / gate on | 1/3 | 83% / 83% | 38% / 30% | 545 s |

Multi-source search beats arXiv-only on usefulness under both judges. Gate off is the default because it completes
3/3 reviews and is five times faster. Its usefulness advantage holds under one judge only. The repeats share the
search cache.

## 3. Judge agreement

Source: [results/eval/judge_agreement_qwen3.8-27b_vs_gemma4-31b.md](results/eval/judge_agreement_qwen3.8-27b_vs_gemma4-31b.md).

| Basis | Pairs | Exact | Within 1 | Cohen's kappa | Linear-weighted kappa |
|---|---|---|---|---|---|
| distinct papers | 20 | 60% | 100% | 0.37 | 0.47 |
| all CSV rows | 58 | 72% | 100% | 0.55 | 0.62 |

The two judges never differ by more than 1 point, and both give a mean score of 1.30 over the distinct papers. Most
disagreements are "related" vs "directly useful". gemma4:31b is the default eval judge.

## 4. Writer × reviewer experiment

Source: [results/eval/writer_reviewer_20261105-173105.md](results/eval/writer_reviewer_20261105-173105.md); design in
[experiment_plans/writer_reviewer.md](experiment_plans/writer_reviewer.md).

- Setup: one base run is forked 3 times per writer. Writers are qwen3.8:27b and gemma4:31b, writing with thinking off.
- Scoring: each paper is scored by both models with thinking on, using 3 reviewer personas each. The composite score
  runs from 0 to 10; Overall runs from 1 to 10.

| Writer | Composite by gemma4:31b | Composite by qwen3.8:27b | Overall by gemma4:31b | Overall by qwen3.8:27b |
|---|---|---|---|---|
| gemma4:31b | 3.31 | 3.34 | 1.89 | 2.22 |
| qwen3.8:27b | 3.24 | 3.32 | 2.00 | 2.33 |

- **No self-preference.** Δ = score of own papers − score of the other writer's papers: gemma4 +0.06, qwen3.8 −0.03
  (composite). Their sum is +0.04 composite and 0.00 Overall.
- **The writers are indistinguishable**: mean composite 3.24–3.34 under both scorers. The in-loop best scores
  (gemma 5.3–6.4, qwen 3.0–3.8) are each writer's own maximum over attempts, so they cannot be compared.
- **Speed:** gemma4:31b is not slower in practice. Writing took 582–616 s of model time vs 660–711 s for qwen3.8:27b,
  and refinement 195–236 s vs 291–304 s.
- **Runaway reviews:** two qwen3.8:27b reviews with thinking on ran away to about 55k tokens and filled the context.
  Review output is now capped at 16k tokens.

## 5. End-to-end MATH run

Source: [results/runs/20261016-113532_MATH_ollama_minimal/summary.md](results/runs/20261016-113532_MATH_ollama_minimal/summary.md).

The fully local pipeline ran from literature review to report refinement in **59.0 min** wall time. It made 58 agent
calls (26.5 min of model time) with 0 failed attempts and 5 format repairs. The experiment code made a further 200
`query_local` calls (93.6 min of model time, run in parallel threads). arXiv rate limiting cost 38.3 min of backoff
during report writing. Final paper quality is low: about 3.3/10 composite and 2/10 Overall (section 4).
