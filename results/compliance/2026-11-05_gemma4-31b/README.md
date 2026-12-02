# Format compliance: gemma4:31b, thinking on vs off (2026-11-05)

Ollama 0.34.0 (Vulkan backend), gemma4:31b (30.7B dense, Q4_K_M, 20 GB, with a 5-layer draft model and a vision projector).
Same prompts and validators as the 2026-10-15 qwen3.8:27b runs; toy task `scripts/toy_task.py`.

```
OLLAMA_THINK=1 python scripts/format_compliance.py --models ollama:gemma4:31b --trials 5 --out results/compliance/2026-11-05_gemma4-31b/think-on/results.json ...
python scripts/format_compliance.py --models ollama:gemma4:31b --trials 5 --no-think --out results/compliance/2026-11-05_gemma4-31b/think-off/results.json ...
```

Thinking on is set explicitly (`OLLAMA_THINK=1` → `reasoning_effort: high`), not left to the model default.
Cells: first-try passes → passes after one repair call, out of 5; then median seconds. qwen3.8:27b columns from `../2026-10-15_qwen3.8-27b/`.

| Prompt case | gemma4 on | s | gemma4 off | s | qwen3.8 on | s | qwen3.8 off | s |
|---|---|---|---|---|---|---|---|---|
| PhD / literature review | 5/5 → 5/5 | 3.2 | 5/5 → 5/5 | 0.6 | 5/5 → 5/5 | 1.6 | 5/5 → 5/5 | 0.3 |
| PhD / plan formulation | 5/5 → 5/5 | 17.6 | 5/5 → 5/5 | 5.0 | 5/5 → 5/5 | 32.0 | 5/5 → 5/5 | 8.7 |
| PhD / results interpretation | 5/5 → 5/5 | 14.4 | 5/5 → 5/5 | 6.2 | 5/5 → 5/5 | 24.4 | 5/5 → 5/5 | 5.3 |
| Postdoc / plan formulation | 5/5 → 5/5 | 15.7 | 5/5 → 5/5 | 4.2 | 5/5 → 5/5 | 22.0 | 5/5 → 5/5 | 7.2 |
| Postdoc / results interpretation | 5/5 → 5/5 | 14.4 | 5/5 → 5/5 | 4.6 | 5/5 → 5/5 | 18.2 | 5/5 → 5/5 | 8.7 |
| MLEngineer / data preparation | 5/5 → 5/5 | 4.8 | 5/5 → 5/5 | 0.8 | 5/5 → 5/5 | 3.9 | 5/5 → 5/5 | 1.2 |
| SWEngineer / data preparation | 5/5 → 5/5 | 24.4 | 5/5 → 5/5 | 3.5 | 5/5 → 5/5 | 13.8 | 5/5 → 5/5 | 2.4 |
| MLESolver / initial REPLACE | 5/5 → 5/5 | 50.0 | 5/5 → 5/5 | 19.7 | 5/5 → 5/5 | 37.6 | 5/5 → 5/5 | 24.8 |
| MLESolver / EDIT or REPLACE | 5/5 → 5/5 | 42.0 | 5/5 → 5/5 | 19.2 | 5/5 → 5/5 | 22.1 | 5/5 → 5/5 | 17.1 |
| PaperSolver / scaffold REPLACE | 5/5 → 5/5 | 12.2 | 5/5 → 5/5 | 3.2 | 5/5 → 5/5 | 7.8 | 5/5 → 5/5 | 3.2 |
| PaperSolver / EDIT | 5/5 → 5/5 | 70.6 | 5/5 → 5/5 | 39.5 | 5/5 → 5/5 | 137.0 | 5/5 → 5/5 | 6.7 |
| Reviewer / review JSON | 5/5 → 5/5 | 30.4 | 5/5 → 5/5 | 15.2 | 5/5 → 5/5 | 42.5 | 5/5 → 5/5 | 21.3 |
| MLE reward / SCORE | 5/5 → 5/5 | 27.9 | 5/5 → 5/5 | 4.1 | 5/5 → 5/5 | 16.1 | 5/5 → 5/5 | 0.3 |
| **First try / after repair (of 65)** | 65 / 65 | | 65 / 65 | | 65 / 65 | | 65 / 65 | |
| **Total model time** | 28.0 min | | 10.1 min | | 32.0 min | | 11.0 min | |

gemma4:31b, both settings: 65/65 first try, 0 repair calls, 0 errors, 0 unfenced replies, 0 `<think>` leaks, no malformed responses.
With thinking on it is faster than qwen3.8:27b on the long cases (PaperSolver EDIT 70.6 s vs 137.0 s) but slower on the short ones
(MLE reward SCORE 27.9 s vs 16.1 s). Off, its total is close to qwen3.8 off (10.1 vs 11.0 min) but PaperSolver EDIT
is much slower (39.5 s vs 6.7 s). This measures format compliance only, not quality.

## VRAM at 64k context (OLLAMA_CONTEXT_LENGTH=65536, KV q8_0, flash attention)

Measured 2026-11-05 on an idle GPU: one 1-token /api/generate call per model, `rocm-smi` used VRAM, buffers from `journalctl -u ollama`.

| | qwen3.8:27b | gemma4:31b |
|---|---|---|
| Layers on GPU | 66/66 | 61/61 (+ draft model 5/5) |
| Weights on GPU | 15.0 GiB | 17.4 GiB + 0.46 GiB draft |
| KV cache | 2.1 GiB (16 attention layers) + 0.25 GiB + 0.73 GiB recurrent state | 2.7 GiB (10 global layers) + 0.62 GiB (50 sliding-window layers, 1536 cells) |
| VRAM used after load | 19.5 GiB | 22.8 GiB (23.4 GiB during the compliance run) |
| `ollama ps` | 17 GB, 100% GPU | 1.5 GB (misreported), 100% GPU |

Both fit the 32 GB card alone with room for the compute buffers; together they do not (about 42 GiB), so with
OLLAMA_MAX_LOADED_MODELS=1 Ollama swaps them (each reload from the page cache takes roughly 15-20 s).
