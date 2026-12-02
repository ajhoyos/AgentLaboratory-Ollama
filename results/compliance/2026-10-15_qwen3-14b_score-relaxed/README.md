# SCORE rerun on qwen3:14b with unfenced-reply relaxation (2026-10-15)

```
python3 scripts/format_compliance.py --models ollama:qwen3:14b --cases SCORE --trials 5
```

| Case | strict fences (2026-10-14) | relaxed |
|---|---|---|
| MLE reward / SCORE | 1/5 → 3/5 | 5/5 → 5/5 (5 unfenced replies accepted) |

The relaxed check wraps a reply in its fence only when its first line is exactly the command word
(`fence_bare_command` in `inference.py`). No malformed responses were logged.
