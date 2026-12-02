# Validation 3.3 after the edit-repair fix (2026-10-15)

```
python scripts/validate_mlesolver.py --config experiment_configs/MATH_ollama_minimal.yaml --out-dir results/validation/2026-10-15_mlesolver_editfix/runN
```

The fix: when an EDIT fails, `code_repair(ctype="edit")` now gets the current code with line numbers plus the failed
command (before: only the failed command, as if it were the code), and `strip_line_numbers` removes `N |` prefixes and
bare `N M` lines from EDIT/REPLACE bodies before execution.

qwen3-coder:latest, `mlesolver-max-steps: 3`, temperature 1.0 (so runs vary). Counts per run:

| | before run1 | before run2 | before run3 | after run1 | after run2 | after run3 |
|---|---|---|---|---|---|---|
| EDITs that failed (after repairs) | 3 | 0 | 2 | 0 | 0 | 0 |
| EDITs that succeeded | 2 | 4 | 3 | 4 | 4 | 4 |
| Code-repair calls | 6 | 2 | 5 | 1 | 0 | 4 |
| Executions hitting a bare `N M` line | 3 | 0 | 2 | 0 | 0 | 0 |
| Model calls | 18 | 12 | 15 | 11 | 10 | 14 |
| Total time | 138 s | 42 s | 57 s | 34 s | 36 s | 45 s |
| Final code re-runs, numbers match | yes | yes | yes | yes | yes | yes |

Totals over three runs: failed EDITs 5 → 0, code-repair calls 13 → 5, line-number artifacts 5 → 0. After the fix, every
edit repair succeeded on its first try (run3: 4 failed edit executions, each fixed by one repair). Three runs per side is
a small sample, but the failure mode (line numbers pasted into code) is gone in all post-fix runs, and the post-fix
runs also record `executions_with_line_number_artifacts: 0` in `summary.json`.

The reward score stayed 0.95 in every run; the held-out-evaluation rule for the reward model is a separate change.
