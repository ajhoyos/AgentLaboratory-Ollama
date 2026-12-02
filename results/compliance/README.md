# Format compliance results

All runs below use the current prompts: unfenced replies accepted when the first line is the command word,
and the mle-solver first step showing the code being edited, with empty history. Toy task: `scripts/toy_task.py`.
Cells: first-try passes → passes after one repair call, out of 5; then median latency in seconds.

| Prompt case | qwen3-coder:latest | qwen3:14b | qwen3.8:27b think on | qwen3.8:27b think off | gemma4:31b think on | gemma4:31b think off |
|---|---|---|---|---|---|---|
| PhD / literature review | 5/5 → 5/5 · 0.2s | 5/5 → 5/5 · 6.5s | 5/5 → 5/5 · 1.6s | 5/5 → 5/5 · 0.3s | 5/5 → 5/5 · 3.2s | 5/5 → 5/5 · 0.6s |
| PhD / plan formulation | 5/5 → 5/5 · 1.1s | 5/5 → 5/5 · 17.7s | 5/5 → 5/5 · 32.0s | 5/5 → 5/5 · 8.7s | 5/5 → 5/5 · 17.6s | 5/5 → 5/5 · 5.0s |
| PhD / results interpretation | 5/5 → 5/5 · 1.7s | 5/5 → 5/5 · 17.4s | 5/5 → 5/5 · 24.4s | 5/5 → 5/5 · 5.3s | 5/5 → 5/5 · 14.4s | 5/5 → 5/5 · 6.2s |
| Postdoc / plan formulation | 5/5 → 5/5 · 1.2s | 5/5 → 5/5 · 10.4s | 5/5 → 5/5 · 22.0s | 5/5 → 5/5 · 7.2s | 5/5 → 5/5 · 15.7s | 5/5 → 5/5 · 4.2s |
| Postdoc / results interpretation | 5/5 → 5/5 · 1.5s | 5/5 → 5/5 · 13.8s | 5/5 → 5/5 · 18.2s | 5/5 → 5/5 · 8.7s | 5/5 → 5/5 · 14.4s | 5/5 → 5/5 · 4.6s |
| MLEngineer / data preparation | 5/5 → 5/5 · 0.1s | 5/5 → 5/5 · 13.1s | 5/5 → 5/5 · 3.9s | 5/5 → 5/5 · 1.2s | 5/5 → 5/5 · 4.8s | 5/5 → 5/5 · 0.8s |
| SWEngineer / data preparation | 5/5 → 5/5 · 0.6s | 5/5 → 5/5 · 36.4s | 5/5 → 5/5 · 13.8s | 5/5 → 5/5 · 2.4s | 5/5 → 5/5 · 24.4s | 5/5 → 5/5 · 3.5s |
| MLESolver / initial REPLACE | 5/5 → 5/5 · 9.5s | 5/5 → 5/5 · 100.7s | 5/5 → 5/5 · 37.6s | 5/5 → 5/5 · 24.8s | 5/5 → 5/5 · 50.0s | 5/5 → 5/5 · 19.7s |
| MLESolver / EDIT or REPLACE | 5/5 → 5/5 · 7.0s | 5/5 → 5/5 · 87.5s | 5/5 → 5/5 · 22.1s | 5/5 → 5/5 · 17.1s | 5/5 → 5/5 · 42.0s | 5/5 → 5/5 · 19.2s |
| PaperSolver / scaffold REPLACE | 5/5 → 5/5 · 1.9s | 4/5 → 5/5 · 17.0s | 5/5 → 5/5 · 7.8s | 5/5 → 5/5 · 3.2s | 5/5 → 5/5 · 12.2s | 5/5 → 5/5 · 3.2s |
| PaperSolver / EDIT | 5/5 → 5/5 · 34.8s | 5/5 → 5/5 · 72.2s | 5/5 → 5/5 · 137.0s | 5/5 → 5/5 · 6.7s | 5/5 → 5/5 · 70.6s | 5/5 → 5/5 · 39.5s |
| Reviewer / review JSON | 5/5 → 5/5 · 4.8s | 5/5 → 5/5 · 19.0s | 5/5 → 5/5 · 42.5s | 5/5 → 5/5 · 21.3s | 5/5 → 5/5 · 30.4s | 5/5 → 5/5 · 15.2s |
| MLE reward / SCORE | 5/5 → 5/5 · 1.7s | 3/5 → 5/5 · 11.5s | 5/5 → 5/5 · 16.1s | 5/5 → 5/5 · 0.3s | 5/5 → 5/5 · 27.9s | 5/5 → 5/5 · 4.1s |
| **First-try total (of 65)** | 65 | 62 | 65 | 65 | 65 | 65 |
| **Repair calls** | 0 | 3 | 0 | 0 | 0 | 0 |
| **Total model time** | 5.7 min | 56.5 min | 32.0 min | 11.0 min | 28.0 min | 10.1 min |

Runs:
- `2026-10-15_qwen3-coder_qwen3-14b/`: qwen3-coder and qwen3:14b, thinking at the model default (qwen3-coder has none; the "thinking on (model default)" header in its `table.log` (local only: it contains machine paths) is a mislabel, fixed in the script).
- `2026-10-15_qwen3.8-27b/think-on/`, `think-off/`: qwen3.8:27b with thinking on (model default) and off (`--no-think`).
- `2026-11-05_gemma4-31b/think-on/`, `think-off/`: gemma4:31b with thinking on (`OLLAMA_THINK=1`) and off (`--no-think`); README there compares it with qwen3.8:27b, including VRAM at 64k context.
- `2026-10-15_qwen3-14b_score-relaxed/`: the SCORE-only check of the fence relaxation on qwen3:14b.

Superseded (old prompts: strict fences, synthetic mle-solver history):
- `2026-10-14_three-models/`: qwen3-coder, gpt-oss:20b (dropped), qwen3:14b.
