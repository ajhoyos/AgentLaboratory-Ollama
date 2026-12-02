# AgentLaboratory-Ollama

Fork of SamuelSchmidgall/AgentLaboratory that runs the full pipeline with local Ollama models. An optional hybrid
mode (planned, not implemented) would use Anthropic models only.

## Read first
- agentlab_ollama_plan.md: the plan (sections 2.x code, 3.x validation)
- RESULTS.md: summary of the measured results
- results/compliance/README.md, results/runs/*/summary.md, results/eval/ (lit-review evals, judge agreement,
  writer experiment), experiment_plans/writer_reviewer.md

## Rules
- Backends: only `ollama:<tag>` and `anthropic:<model-id>`. Do not add OpenAI, DeepSeek or Gemini; their code was
  removed. `anthropic:` is refused at startup until the budget guard (plan 2.8) exists.
- No Anthropic call without the budget guard and hard caps (plan section 2.8).
- Environment: a conda env with the ROCm build of torch. Install only with
  `pip install -r requirements-local.txt -c constraints-rocm.txt`; never upgrade torch.
- GPU: one 32 GB GPU (Radeon AI Pro R9700). Never run two GPU jobs at once.
- Ollama settings used: MAX_LOADED_MODELS=1, CONTEXT_LENGTH=65536, FLASH_ATTENTION=1, KV_CACHE_TYPE=q8_0,
  KEEP_ALIVE=30m (systemd drop-ins). Keep OLLAMA_HOST on 127.0.0.1 unless another machine needs access.
- External APIs (arXiv, Semantic Scholar, Unpaywall) always go through the shared rate-limit layer and cache. No retry
  loops on top of its backoff. A source that gives up is skipped for the rest of the run (open-access PDF hosts
  excepted). Test with mocks.
- Before any long run: `python scripts/smoke_tools.py` (makes real API calls). Offline: `python scripts/test_writer_reviewer.py`.
- Long runs (ai_lab_repo.py) belong in tmux.

## Validated models
- qwen3-coder:latest: literature review, data preparation, running experiments, query_local
- qwen3.8:27b: plan formulation and results interpretation (thinking on), report writing (thinking off)
- gemma4:31b (thinking on): report refinement, and the eval judge (`eval-judge` in the YAML, read by eval_lit_review.py)

## Literature review
- YAML: `lit-review-sources: multi | arxiv` (default multi), `lit-review-relevance-gate` (optional, default False),
  `local-library` (optional PDF folder).
- Env: SEMANTIC_SCHOLAR_API_KEY (without it S2 answers 429), AGENTLAB_UNPAYWALL_EMAIL (enables Unpaywall).
- Results (3 reviews/condition; judge qwen3.8:27b results/eval/lit_review_20261104-174752.md, [gemma4:31b judge]
  lit_review_20261105-145253.md, agreement judge_agreement_qwen3.8-27b_vs_gemma4-31b.md): multi+gate off 3/3 complete,
  precision 100% [100%], directly useful 100% [60%], 124 s; multi+gate on 2/3, 100% [89%], 58% [64%], 632 s;
  arxiv+gate off 3/3, 73% [67%], 0% [0%]; arxiv+gate on 1/3, 83% [83%], 38% [30%] (repeats share the search cache).

## Writer experiment (2026-11-05)
- results/eval/writer_reviewer_20261105-173105.md; 2 writers (qwen3.8:27b, gemma4:31b; thinking off) × 3 forks of one
  base run, each paper scored by both models (3 reviewers, thinking on). Total wall time 3.1 h.
- No self-preference: Δ_qwen −0.03, Δ_gemma +0.06, sum +0.04 composite (0.00 Overall). Writer means 3.24–3.34 under
  both scorers: the writers are indistinguishable. The in-loop best (gemma 5.3–6.4, qwen 3.0–3.8) is each writer's own
  max over attempts and not comparable.
- gemma4 is not slower in practice: writing model time 582–616 s vs qwen 660–711 s, refinement 195–236 s vs 291–304 s.
  Two qwen3.8 reviews with thinking on ran away to ~55k tokens (CONTEXT_FULL), now capped at 16k output tokens.

## Layout
- README.md: user-facing overview; RESULTS.md: results summary; docs/UPSTREAM_README.md: the archived upstream README
- experiment_configs/MATH_ollama_minimal.yaml: validation config; wr_qwen.yaml, wr_gemma.yaml: writer experiment
- results/runs/<timestamp>_<config>/: run outputs (only summaries are committed)
- Resume: `--load-existing-path` appends to the source run and keeps its models. `--fork-from <lab> --variant <name>`
  runs a copy in results/runs/<ts>_<config>_<variant>/ (fork.json; the source run is sha256-checked, exit 3 if changed).
  `--stop-after <subtask>` saves and exits 0 after that subtask.
- Exit codes: 3 a fork changed its source run; 4 the literature review added fewer than half of num-papers-lit-review
  papers (stops before plan formulation; resume with `--allow-short-review` to go on); 5 the next subtask has a
  `PLACEHOLDER:` task note (write real notes in the YAML; a resume or fork replaces the saved placeholder).
- scripts/: smoke_tools.py, summarize_run.py, format_compliance.py, run_lit_review.py, eval_lit_review.py,
  compare_judges.py, score_papers.py (cross-scoring and self-preference), run_writer_reviewer.sh (the whole writer
  experiment, for tmux), fetch_papers.py (seed PDFs into the YAML's local-library through the rate-limited sources),
  toy_task.py (toy task for the validation scripts), validate_mlesolver.py (mle-solver validation, plan 3.3),
  test_writer_reviewer.py (offline stubbed tests: stop-after, fork, score_papers, output cap, citation search,
  backends, short review, placeholder notes)
