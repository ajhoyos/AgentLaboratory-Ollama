# Validation 3.3: mle-solver alone on the toy task (2026-10-15)

```
python scripts/validate_mlesolver.py --config experiment_configs/MATH_ollama_minimal.yaml --out-dir results/validation/2026-10-15_mlesolver
```

Task: `scripts/toy_task.py` (logistic regression vs. MLP on sklearn breast cancer). Model: the config's running-experiments
model, `ollama:qwen3-coder:latest` (no thinking); scoring on the same model. `mlesolver-max-steps: 3`.

| Step | Time | Model calls | Format repairs | Code repairs | Outcome | Best reward score |
|---|---|---|---|---|---|---|
| initial_solve | 11.5 s | 2 | 0 | 0 | REPLACE succeeded | 0.95 |
| solve 1 | 98.3 s | 12 | 1 | 6 | 3 EDIT attempts failed (IndentationError), then REPLACE succeeded | 0.95 |
| solve 2 | 25.8 s | 4 | 0 | 0 | EDIT succeeded | 0.95 |

Total 137.8 s, 18 calls, 0 failed attempts, 53k input / 12k output tokens, 1 malformed response.

- **Final code runs:** re-executing `run_experiments.py` the way the solver does (dataset code + code) succeeds, and every
  number it prints matches `experiment_output.log` exactly (fixed `random_state`): LogReg acc 0.9737, F1 0.9794;
  MLP acc 0.9772, F1 0.9821 (5-fold stratified CV).
- **Reward score:** 0.95 is the reward model's 0-1 grade of plan adherence, not a metric. The code does follow the plan
  (stratified 5-fold CV, accuracy and F1, ROC and confusion-matrix figures), but the ROC curves and confusion matrices
  are computed on the training data (models refit on all data, then predict on it). The reward model did not flag this.
- **Failed EDITs in solve 1:** each failed edit inserted its line-number pair (`23 27`, `40 88`, `40 89`) into the code.
  `code_repair(ctype="edit")` is given the failed EDIT command as "the code", not the current numbered code, so the repair
  model cannot produce a correct line edit; the malformed response is the repair model saying so.

Files: `summary.json`, `calls.jsonl`, `malformed.jsonl`, `run_experiments.py`, `experiment_output.log`,
`rerun_output.log`, `run.log` (local only: it contains machine paths). The figures are written here but ignored by git (`Figure*.png`).
