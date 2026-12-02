# Plan: writer experiment with cross-scoring (run 2026-11-05)

Results: `results/eval/writer_reviewer_20261105-173105.md`, summary in CLAUDE.md ("Writer experiment") and
`reports/2026-11-06_writer-reviewer-followups.md`.

Question: does the model that **writes** the paper change its score? And does each model score its own papers higher
than the other model's (self-preference)?

Models: qwen3.8:27b (q) and gemma4:31b (g). Both pass format compliance 65/65 with thinking on and off
(`results/compliance/2026-11-05_gemma4-31b/README.md`).

## Design

| Factor | Levels | What it sets |
|---|---|---|
| Writer | q, g | `phase-backends.report writing` (thinking off) and `report refinement` (thinking on) |
| Repeat | 1, 2, 3 | same saved state, new sampling |

That makes 2 × 3 = 6 variants, all forked from one base run that stops after results interpretation.

**In-loop scoring stays on the writer.**
- There is no `reward-model` override, so PaperSolver's `reward_llm` is the writer model and it scores with the writer's thinking setting (off).
- Report writing never swaps models, so each paper depends only on its writer and the shared state.

**Report refinement also uses the writer, with thinking on.**
- Under `review_override` it makes one round of three reviews and ends, so it never changes the paper.
- Its reviews are exactly the post-hoc review by the writer (same `ReviewersAgent`, same plan, same report, thinking on, temperature 0), so `score_papers.py` reuses them.

**Shared base run:** everything before report writing comes from one run of the validated config (`MATH_ollama_minimal.yaml`):
- multi-source literature review with the gate off
- qwen3-coder for literature review, data preparation and experiments
- qwen3.8:27b with thinking on for planning and interpretation

## Scoring and self-preference

Every final paper gets the three-persona `ReviewersAgent` review from **both** models, with thinking on. The paper's score is
the mean of the three composite reviewer-form scores (0–10, the same score the pipeline uses everywhere). The mean
"Overall" rating (1–10) is reported beside it.

- **The writer's own score:** reused from the variant's `refinement_reviews.jsonl`. It is reused only when the model is the same, thinking is on, and the sha256 of both the report and the plan matches.
- **The other model:** scores fresh, which is 6 papers × 3 reviews = 18 calls.
- `--rescore-all` scores everything fresh.

Self-preference, with S_m(w) = the mean score that scorer m gives to the papers written by w (over the 3 repeats):
- Δ_q = S_q(q) − S_q(g)
- Δ_g = S_g(g) − S_g(q)
- Δ_q + Δ_g: any real quality difference between the writers enters Δ_q and Δ_g with opposite signs and cancels, so a positive sum is self-preference.

**Caveats**
- Each writer also picked its best edit by its own in-loop score (thinking off). Δ therefore includes "the paper was optimised against this model", and this design cannot separate that from pure self-preference.
- n = 3 per writer and one base state (one topic, one set of experiment results), so the numbers are descriptive, with no significance tests.

## Code (one commit each, tested with stubbed models; `scripts/test_writer_reviewer.py`)

1. **`--stop-after <subtask>`.** After that subtask, `save_state` and exit 0. Nothing after it starts.
2. **`--fork-from <lab folder> --variant <name>`.** This creates `results/runs/<ts>_<config>_<variant>/<lab>/` with its own `run.log`
   and `config.yaml`. It copies `state.pkl`, `src/`, `tex/` and `Figure_*.png`, but no logs, and sets `lab_dir` to the new folder.
   It writes `fork.json` with the source, the sha256 of the source `state.pkl`, the git hash, the variant and the overrides.
   A sha256 manifest of every file in the source run folder is taken before the fork and checked after it, even if the fork
   fails. A mismatch exits with status 3.
3. **Model overrides on fork.** For subtasks the saved state has not finished, the YAML's `phase-backends`, `reward-model`
   and `review-model` replace the saved ones. Finished subtasks keep their recorded models. A plain resume still keeps the
   saved models. Report refinement also writes `refinement_reviews.jsonl` (model, think, report and plan sha256, the three
   reviews).
4. **`scripts/score_papers.py`.**
   - It scores each final `report.txt` with both models and groups the calls by scorer; the model already loaded goes first.
   - It reuses the refinement reviews and caches fresh reviews in `results/cache/score_papers/`.
   - It writes `results/eval/writer_reviewer_<ts>.{csv,md}`.

Variant configs: `experiment_configs/wr_qwen.yaml` and `wr_gemma.yaml`. Each is `MATH_ollama_minimal.yaml` with:
```yaml
report writing:    {model: "ollama:<writer>", think: off}
report refinement: {model: "ollama:<writer>", think: on}
```

## Model swaps

The two models never share the GPU:
- At 64k context, qwen3.8 uses 19.5 GiB and gemma4 22.8 GiB of the 32 GiB card.
- `OLLAMA_MAX_LOADED_MODELS=1`, so Ollama unloads one before loading the other.
- A reload from the page cache takes about 15–20 s.

There are no swaps inside any variant, because writing, in-loop scoring and refinement all use the writer. Thinking on and
off is a per-request setting and needs no reload.

Order:
- base, which ends on qwen3.8
- qwen r1–r3, with no swap
- gemma r1–r3, one swap
- scoring: gemma scores the qwen papers first, with no swap, then one swap to qwen for the gemma papers

That makes 2 swaps after the base run. The base run swaps qwen3-coder and qwen3.8 only at phase boundaries, as before.

## Time estimate

Measured basis: validated run 20261016-113532.

Report writing took 937.5 s:

| Part | Time |
|---|---|
| Sections and scaffold | ~383 s |
| 3 EDITs | 100.6 s in total |
| 3 in-loop reviews, thinking off | 116 s |
| Search queries and readme | 44 s |
| Outside the model (arXiv section search, compile) | ~295 s |

Report refinement: 3 reviews with thinking on, 426 s.

gemma4 is scaled by its compliance latencies, as a ratio of medians to qwen3.8:

| Call | gemma4 / qwen3.8 | Ratio |
|---|---|---|
| PaperSolver EDIT, thinking off | 39.5 / 6.7 s | ×5.9; spread is wide (gemma 5.6–55 s, qwen 2–90 s), and the ratio of trial means is ×1.3 |
| Scaffold REPLACE | 3.2 / 3.2 s | ×1.0 |
| Reviewer, thinking off | 15.2 / 21.3 s | ×0.71 |
| Reviewer, thinking on | 30.4 / 42.5 s | ×0.72 |

| Step | Estimate |
|---|---|
| Base run to results interpretation | ~37 min (run 2: 36.3 min, of which experiments 26.8) |
| qwen variant, ×3 | ~23 min each: writing 15.6 + refinement 7.1 |
| gemma variant, ×3 | ~21–28 min each: writing 15.6–23.3 (EDITs 2.2–9.9 at ×1.3–×5.9) + refinement ~5.1 |
| Scoring (18 fresh reviews) | ~37 min: 9 gemma reviews of qwen papers × ~102 s + 9 qwen reviews of gemma papers × ~142 s |
| Swaps | < 1 min |
| **Total** | **~3.4–3.8 h**, sequential in tmux (~+36 min with `--rescore-all`). The gemma EDIT latency is the least certain part. |

## Output (`results/eval/writer_reviewer_<ts>.md` and `.csv`)

Per paper:

| Variant | Writer | Repeat | In-loop best (writer, thinking off) | Score by q | Score by g | Overall by q | Overall by g | Reused / fresh |
|---|---|---|---|---|---|---|---|---|

Means, with writers as rows and scorers as columns, then Δ_q, Δ_g and Δ_q + Δ_g. The CSV has one row per paper,
scorer and persona, with the score, Overall and source.

## Commands (you run them in tmux)

To run them all, use `scripts/run_writer_reviewer.sh`. It has the same steps, with these additions:
- a timestamp before each step
- it stops at the first failure
- it checks that the base run stopped cleanly
- it scores only the forks it created
- it prints the table and the `source_unchanged` check at the end
- everything is also logged to `results/runs/run_writer_reviewer_<ts>.log`

The individual commands:

```bash
conda activate torch-rocm && cd <repo>
python scripts/test_writer_reviewer.py          # offline, stubbed (~1 min)
python scripts/smoke_tools.py

# 1. base run, stops after results interpretation (~37 min)
python ai_lab_repo.py --yaml-location experiment_configs/MATH_ollama_minimal.yaml --stop-after "results interpretation"
BASE=$(ls -d results/runs/*_MATH_ollama_minimal | tail -1)/paper0_lab1
python scripts/summarize_run.py --run-dir $(dirname $BASE)

# 2. six forks: qwen r1-r3, then gemma r1-r3 (~2.5-2.9 h); stops at the first failure (a changed source exits 3)
for w in qwen gemma; do for r in 1 2 3; do
  python ai_lab_repo.py --yaml-location experiment_configs/wr_$w.yaml --fork-from $BASE --variant r$r || break 2
done; done

# 3. cross-scoring: 18 fresh reviews, 18 reused (~37 min); prints and writes results/eval/writer_reviewer_<ts>.md/.csv/.json
python scripts/score_papers.py results/runs/*_wr_qwen_r[123] results/runs/*_wr_gemma_r[123]

# 4. per-fork summaries (time, calls, reviews)
for d in results/runs/*_wr_*_r[123]; do python scripts/summarize_run.py --run-dir $d; done
```

The final results table is the `.md` from step 3:
- one row per paper: in-loop best and scores by both models
- writer × scorer means
- Δ_q, Δ_g and their sum

Each fork's `fork.json` must say `"source_unchanged": true`.
