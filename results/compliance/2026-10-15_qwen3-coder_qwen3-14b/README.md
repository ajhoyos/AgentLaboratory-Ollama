# Format compliance rerun: qwen3-coder:latest and qwen3:14b with current prompts (2026-10-15)

```
python3 scripts/format_compliance.py --models ollama:qwen3-coder:latest ollama:qwen3:14b --trials 5
```

Same prompts as the qwen3.8:27b runs (unfenced-reply relaxation, mle-solver first step with empty history), so all
current results are comparable; see `../README.md` for the combined table. Thinking was at the model default for both
(qwen3-coder has no thinking; the "thinking on (model default)" header in `table.log` (local only: it contains machine paths) is a cosmetic mislabel).

- qwen3-coder: 65/65 first try, 0 repairs, 5.7 min total.
- qwen3:14b: 62/65 first try, 65/65 after repair (3 repairs), 56.5 min total.

qwen3:14b malformed responses (`malformed.jsonl`):
- MLE reward / SCORE (2): an opened ```` ```SCORE ```` fence that was never closed, followed by prose. This is not the
  bare-first-line case the relaxation accepts; the repair call fixed both.
- PaperSolver / scaffold (1): an unrelated reply (Chinese text about a Python class) after a stripped `<think>` block;
  repaired.
