# Format compliance: qwen3.8:27b, thinking on vs off (2026-10-15)

Ollama 0.34.0, qwen3.8:27b (27.3B dense, Q4_K_M, 17 GB). Run after the unfenced-reply relaxation
and the mle-solver solve_prompt fix, so the MLESolver EDIT case uses the real first-step prompt with empty history.

```
python3 scripts/format_compliance.py --models ollama:qwen3.8:27b --trials 5              # think-on/
python3 scripts/format_compliance.py --models ollama:qwen3.8:27b --trials 5 --no-think   # think-off/
```

`--no-think` sets `OLLAMA_THINK=0`, which sends `reasoning_effort: "none"` on Ollama's /v1/chat/completions.
Cells are first-try passes → passes after one repair call, out of 5.

| Prompt case | thinking on | median s | thinking off | median s |
|---|---|---|---|---|
| PhD / literature review | 5/5 → 5/5 | 1.6 | 5/5 → 5/5 | 0.3 |
| PhD / plan formulation | 5/5 → 5/5 | 32.0 | 5/5 → 5/5 | 8.7 |
| PhD / results interpretation | 5/5 → 5/5 | 24.4 | 5/5 → 5/5 | 5.3 |
| Postdoc / plan formulation | 5/5 → 5/5 | 22.0 | 5/5 → 5/5 | 7.2 |
| Postdoc / results interpretation | 5/5 → 5/5 | 18.2 | 5/5 → 5/5 | 8.7 |
| MLEngineer / data preparation | 5/5 → 5/5 | 3.9 | 5/5 → 5/5 | 1.2 |
| SWEngineer / data preparation | 5/5 → 5/5 | 13.8 | 5/5 → 5/5 | 2.4 |
| MLESolver / initial REPLACE | 5/5 → 5/5 | 37.6 | 5/5 → 5/5 | 24.8 |
| MLESolver / EDIT or REPLACE | 5/5 → 5/5 | 22.1 | 5/5 → 5/5 | 17.1 |
| PaperSolver / scaffold REPLACE | 5/5 → 5/5 | 7.8 | 5/5 → 5/5 | 3.2 |
| PaperSolver / EDIT | 5/5 → 5/5 | 137.0 | 5/5 → 5/5 | 6.7 |
| Reviewer / review JSON | 5/5 → 5/5 | 42.5 | 5/5 → 5/5 | 21.3 |
| MLE reward / SCORE | 5/5 → 5/5 | 16.1 | 5/5 → 5/5 | 0.3 |

Both settings: 65/65 first try, 0 repair calls, 0 unfenced replies needed, 0 `<think>` leaks, no malformed responses.
Total model time over 65 trials: 32.0 min with thinking, 11.0 min without.
This measures format compliance only, not the quality of the plans, code or papers.
