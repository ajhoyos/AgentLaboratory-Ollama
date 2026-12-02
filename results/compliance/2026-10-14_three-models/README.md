# Format compliance: qwen3-coder:latest, gpt-oss:20b, qwen3:14b (2026-10-14)

Command (Ollama 0.34.0, the first version of `scripts/format_compliance.py`):

```
python3 scripts/format_compliance.py --models ollama:qwen3-coder:latest ollama:gpt-oss:20b ollama:qwen3:14b --trials 5
```

Strict fence check (before the unfenced-reply relaxation). The MLESolver EDIT case used one synthetic history entry.
Cells are first-try passes → passes after one repair call, out of 5.

| Prompt case | qwen3-coder:latest | gpt-oss:20b | qwen3:14b |
|---|---|---|---|
| PhD / literature review | 5/5 → 5/5 | 2/5 → 5/5 | 5/5 → 5/5 |
| PhD / plan formulation | 5/5 → 5/5 | 1/5 → 4/5 | 5/5 → 5/5 |
| PhD / results interpretation | 5/5 → 5/5 | 1/5 → 4/5 | 5/5 → 5/5 |
| Postdoc / plan formulation | 5/5 → 5/5 | 2/5 → 4/5 | 4/5 → 5/5 |
| Postdoc / results interpretation | 5/5 → 5/5 | 4/5 → 4/5 | 5/5 → 5/5 |
| MLEngineer / data preparation | 5/5 → 5/5 | 0/5 → 2/5 | 5/5 → 5/5 |
| SWEngineer / data preparation | 5/5 → 5/5 | 3/5 → 4/5 | 5/5 → 5/5 |
| MLESolver / initial REPLACE | 5/5 → 5/5 | 3/5 → 5/5 | 5/5 → 5/5 |
| MLESolver / EDIT or REPLACE | 5/5 → 5/5 | 5/5 → 5/5 | 5/5 → 5/5 |
| PaperSolver / scaffold REPLACE | 5/5 → 5/5 | 5/5 → 5/5 | 5/5 → 5/5 |
| PaperSolver / EDIT | 5/5 → 5/5 | 3/5 → 5/5 | 5/5 → 5/5 |
| Reviewer / review JSON | 5/5 → 5/5 | 5/5 → 5/5 | 5/5 → 5/5 |
| MLE reward / SCORE | 5/5 → 5/5 | 0/5 → 0/5 | 1/5 → 3/5 |

Repairs needed: qwen3-coder 0, gpt-oss 31, qwen3:14b 5. Total time over 65 trials: 4 / 21 / 37 min.
No `<think>` leaks in content on any model.

Failure types (see `malformed.jsonl`, 51 entries):
- Fence dropped, content correct: every SCORE failure was `SCORE\n0.x` with no backticks; several gpt-oss agent replies were `DIALOGUE\n…` / `PLAN\n…`. Repair prompts mostly got the same unfenced reply back.
- gpt-oss empty content (13 replies), mostly MLEngineer data preparation and PhD literature review.
- gpt-oss HTTP 500 `error parsing tool call: raw='```SUMMARY…'` from Ollama (11), recovered by query_model's retries.

Files: `table.log` (stdout; local only: it contains machine paths), `results.json` (per-trial), `malformed.jsonl` (malformed-response log).
