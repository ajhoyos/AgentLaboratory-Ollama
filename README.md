# AgentLaboratory-Ollama

AgentLaboratory-Ollama is a local-first fork of [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory) by Samuel
Schmidgall et al. It runs the whole research workflow on local [Ollama](https://ollama.com) models: literature
review, plan, experiments, results interpretation, report writing and review. It needs no cloud API. All credit for
the design and the original code goes to the upstream authors. Like upstream, it is released under the MIT license
([LICENSE](LICENSE)). The upstream README is archived in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

<p align="center">
  <img src="media/AgentLabWF.png" alt="Agent Laboratory workflow" style="width: 90%;">
  <br><em>The Agent Laboratory workflow (figure from the upstream project).</em>
</p>

The porting plan, the hardware notes and the validation steps are in [agentlab_ollama_plan.md](agentlab_ollama_plan.md).
A summary of the measured results is in [RESULTS.md](RESULTS.md).

## What's different from upstream

- **Local backends.** Models are written `ollama:<tag>`, with a model and thinking setting per phase. The OpenAI,
  DeepSeek and Gemini code is removed.
  - A hybrid mode with `anthropic:<model-id>` is planned but **not implemented**. It is refused at startup until the
    budget guard from plan section 2.8 exists.
  - Any other model prefix fails at startup with a clear message.
- **Tuned for one 32 GB GPU** (Radeon AI Pro R9700).
  - torch is the ROCm 7.2 build, pinned in [constraints-rocm.txt](constraints-rocm.txt).
  - Ollama runs as a systemd service with a 64k context, one loaded model at a time and a q8_0 KV cache. On this
    machine Ollama used its Vulkan backend.
- **Multi-source literature review.**
  - Search goes to Semantic Scholar first, with arXiv as fallback.
  - Full text comes from arXiv, open-access PDFs, Unpaywall or a local PDF library, falling back to the abstract.
  - The paper-solver's citation searches use the same backend.
  - A relevance gate is optional.
  - A source that gives up is skipped for the rest of the run.
- **Robustness.**
  - Command, review and score replies are format-checked, with one repair call. Malformed replies are logged.
  - Paper sources fail soft, through a shared rate-limit layer with a disk cache.
  - Review and scoring calls have a 16k output cap, thinking included.
  - Each run writes per-call logs (`calls.jsonl`) and a per-phase time log.
- **Resume and fork.**
  - `--load-existing-path` resumes a saved lab.
  - `--stop-after <subtask>` saves the lab and exits after that subtask.
  - `--fork-from <lab> --variant <name>` runs a copy of a saved lab in a new run folder, and checks with sha256 that
    the source run is left unchanged.
- **Run guards.**
  - A literature review that added fewer than half of `num-papers-lit-review` papers stops the run before plan
    formulation (exit 4); `--allow-short-review` goes on.
  - A task note starting with `PLACEHOLDER:` stops the run before its subtask (exit 5), until the YAML has real notes.
- **Evaluation tools** for format compliance, literature-review quality, judge agreement, cross-scoring of papers and
  run summaries. See [Tools](#tools).

## Status

| Run | Code | Result |
|---|---|---|
| MATH example, end to end (run 20261016-113532) | first fully local version | 59.0 min wall time |
| Writer experiment, 2026-11-05 | the writer-experiment version (fork and stop-after support) | base run through results interpretation: 20.6 min; report writing + refinement: 14–33 min per variant |
| Offline checks | current version | stubbed tests 8/8 (`scripts/test_writer_reviewer.py`), `smoke_tools.py` 11/11 |

The current version has **not** yet had an end-to-end GPU run with its new defaults: gemma4 refinement, capped reviews and
multi-source citation search.

Validated models per phase (`experiment_configs/MATH_ollama_minimal.yaml`):

| Phase | Model | Thinking |
|---|---|---|
| literature review, data preparation, running experiments (and `query_local` in experiment code) | `qwen3-coder:latest` | model default |
| plan formulation, results interpretation | `qwen3.8:27b` | on |
| report writing | `qwen3.8:27b` | off |
| report refinement, eval judge | `gemma4:31b` | on |

## Requirements and setup

Tested on Ubuntu Linux with ROCm 7.2, a Radeon AI Pro R9700 and Ollama 0.34 (plan section 1b). The pinned torch build
is in `constraints-rocm.txt`.

1. **Python environment** (conda env `torch-rocm`). Install the torch build for your GPU first. Then install the rest,
   keeping torch pinned:
   ```bash
   pip install -r requirements-local.txt -c constraints-rocm.txt
   ```
   Never upgrade torch. [requirements-local.txt](requirements-local.txt) explains how to create `constraints-rocm.txt`
   for another GPU.
2. **Ollama** as a systemd service, configured through drop-ins in `/etc/systemd/system/ollama.service.d/`:
   - `OLLAMA_MAX_LOADED_MODELS=1`
   - `OLLAMA_CONTEXT_LENGTH=65536`
   - `OLLAMA_FLASH_ATTENTION=1`
   - `OLLAMA_KV_CACHE_TYPE=q8_0`
   - `OLLAMA_KEEP_ALIVE=30m`
   - `OLLAMA_HOST` (see [Known limitations](#known-limitations))

   Plan section 1b has the details. Then pull the models:
   ```bash
   ollama pull qwen3-coder:latest && ollama pull qwen3.8:27b && ollama pull gemma4:31b
   ```
3. **Environment variables.** All are optional.

   | Variable | Effect |
   |---|---|
   | `SEMANTIC_SCHOLAR_API_KEY` (or `S2_API_KEY`) | Semantic Scholar API key. Without it, requests share the public pool and often get 429s. |
   | `AGENTLAB_UNPAYWALL_EMAIL` | Enables Unpaywall lookups for open-access PDFs. |
   | `AGENTLAB_SCORING_MAX_TOKENS` | Output cap for review and scoring calls. Default 16384, thinking included. |
   | `OLLAMA_BASE_URL` | Ollama's OpenAI-compatible endpoint. Default `http://localhost:11434/v1`. |
   | `OLLAMA_TIMEOUT` | Per-request timeout in seconds. Default 1800. |
   | `AGENTLAB_LOCAL_MODEL`, `AGENTLAB_LOCAL_THINK` | Override the model and thinking setting that `query_local()` uses in generated experiment code. By default these come from the running-experiments phase. |

4. **Local library** (optional): set `local-library: ~/papers` in the YAML. The folder is searched recursively, and its
   PDFs are used for full text when a paper has no open-access copy.
5. **LaTeX** is optional. The example config sets `compile-latex: False`.

## Quick start

```bash
conda activate torch-rocm
python scripts/smoke_tools.py      # external tools (arXiv, Semantic Scholar, PDFs, datasets, code executor); no LLM calls
python ai_lab_repo.py --yaml-location experiment_configs/MATH_ollama_minimal.yaml   # the default config; run it in tmux
python scripts/summarize_run.py    # summary of the newest run (or --run-dir results/runs/<run>)
```

Each run writes to `results/runs/<timestamp>_<config>/`. That folder holds `config.yaml`, `run.log` and the lab
folder. The lab folder has `state.pkl`, `report.txt`, `calls.jsonl`, `phase_log.jsonl` and the other logs.

## Configuration

Copy `experiment_configs/MATH_ollama_minimal.yaml`; its comments explain the settings. The keys this fork adds:

```yaml
llm-backend: "ollama:qwen3-coder:latest"          # model for any phase not listed below
think: default                                     # default thinking for all phases: on | off | default
phase-backends:                                    # per phase: "ollama:<tag>" or {model, think}
  plan formulation:  {model: "ollama:qwen3.8:27b", think: on}
  report writing:    {model: "ollama:qwen3.8:27b", think: off}
  report refinement: {model: "ollama:gemma4:31b", think: on}
# reward-model: {model: "ollama:<tag>", think: on}   # optional: in-loop scoring model (default: the loop's own model)
# review-model: {model: "ollama:<tag>", think: on}   # optional: report reviewers (default: the report-refinement model)
# lit-review-backend: "ollama:<tag>"                 # optional: AgentRxiv summaries (default: the literature-review model)
lit-review-sources: multi                          # multi (Semantic Scholar + fallbacks) or arxiv (upstream behaviour)
lit-review-relevance-gate: False                   # optional: the model must approve each ADD_PAPER
# local-library: ~/papers                          # optional PDF folder for full text
eval-judge: {model: "ollama:gemma4:31b", think: on} # judge for scripts/eval_lit_review.py; the pipeline ignores it
```

Valid phase names: literature review, plan formulation, data preparation, running experiments, results interpretation,
report writing, report refinement. Task instructions per phase go in `task-notes`.

## Tools

| Script | Purpose |
|---|---|
| [scripts/smoke_tools.py](scripts/smoke_tools.py) | Tests the external tools: arXiv, Semantic Scholar, open-access PDF, Unpaywall, local library, source skip, paper IDs, HF datasets, MATH-500, code executor. No LLM calls. |
| [scripts/summarize_run.py](scripts/summarize_run.py) | Summary per subtask: model, thinking, calls, time, tokens, format repairs, context overflows, output-cap hits, and an Anthropic cost estimate. |
| [scripts/format_compliance.py](scripts/format_compliance.py) | Format-compliance test of a model on the pipeline's 13 prompt types (plan 3.2). |
| [scripts/validate_mlesolver.py](scripts/validate_mlesolver.py) | Runs the mle-solver alone on a toy task (plan 3.3). |
| [scripts/toy_task.py](scripts/toy_task.py) | The toy task shared by the two validation scripts above. |
| [scripts/run_lit_review.py](scripts/run_lit_review.py) | Runs only the literature review, for A/B tests of paper sources and the relevance gate. |
| [scripts/eval_lit_review.py](scripts/eval_lit_review.py) | Scores the papers each literature review added with an independent judge, and compares conditions. |
| [scripts/compare_judges.py](scripts/compare_judges.py) | Agreement between two judges' scores: exact, within 1, Cohen's kappa, disagreements. |
| [scripts/score_papers.py](scripts/score_papers.py) | Scores final papers with several models as reviewers, and measures self-preference. |
| [scripts/run_writer_reviewer.sh](scripts/run_writer_reviewer.sh) | The whole writer experiment ([experiment_plans/writer_reviewer.md](experiment_plans/writer_reviewer.md)), for tmux. |
| [scripts/fetch_papers.py](scripts/fetch_papers.py) | Downloads seed papers into the YAML's `local-library` folder (`--config`) through the rate-limited sources (arXiv; Semantic Scholar, open-access PDF, Unpaywall). |
| [scripts/test_writer_reviewer.py](scripts/test_writer_reviewer.py) | Offline tests with stubbed models: stop-after, fork, score_papers, output cap, citation search, backends, short review, placeholder notes. |

## Results

All the results come from the MATH example, which uses 20 MATH-500 questions.

- **Literature review** (3 reviews per condition): multi-source with the gate off completed 3/3 reviews. Its papers
  were judged directly useful 100% of the time by qwen3.8:27b and 60% by gemma4:31b. arXiv-only scored 0% under both
  judges.
- **Judge agreement:** the two judges agree within 1 point on every paper, with Cohen's kappa 0.37 over distinct papers
  and 0.55 over all rows.
- **Format compliance:** qwen3.8:27b and gemma4:31b pass 65/65 prompts on the first try, with thinking on and off.
- **Writer experiment:** qwen3.8:27b and gemma4:31b, 3 papers each, every paper scored by both models. Neither model
  scores its own papers higher, and the two writers can't be told apart. Mean composite scores are 3.2–3.3/10.

Details are in [RESULTS.md](RESULTS.md), [results/eval/](results/eval/), [results/compliance/](results/compliance/) and
the run summaries under `results/runs/*/summary.md`.

## Known limitations

- **GPU training tasks are untested.** The experiments so far only prompt a local model.
  - Code that trains on the GPU shares VRAM with the loaded Ollama model. qwen3.8:27b uses 19.5 GiB and gemma4:31b
    22.8 GiB, at 64k context.
  - Experiment code has a 600 s execution limit (`tools.execute_code`).
- **Generated code runs on your machine.** The agents' code runs in a separate process under your user account,
  without any sandbox. The plan doc suggests Docker.
- **Ollama network exposure.** Ollama listens only on 127.0.0.1 by default. The service setup used here sets
  `OLLAMA_HOST=0.0.0.0`, which makes it listen on every interface with no authentication. Use `127.0.0.1` unless
  another machine needs access.
- **Paper quality is low.** On the MATH example the final papers score about 3.3/10 on the reviewer-form composite and
  about 2/10 Overall, under both reviewers.

## Notice

This project is a derivative of [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory) by Samuel
Schmidgall, Yusheng Su, Ze Wang, Ximeng Sun, Jialian Wu, Xiaodong Yu, Jiang Liu, Michael Moor, Zicheng Liu and Emad
Barsoum, described in the paper "Agent Laboratory: Using LLM Agents as Research Assistants"
([arXiv:2501.04227](https://arxiv.org/abs/2501.04227)). It also keeps AgentRxiv by Samuel Schmidgall and Michael Moor
([arXiv:2503.18102](https://arxiv.org/abs/2503.18102)). The original code is Copyright (c) 2025 Samuel Schmidgall and
is used under the MIT license; that copyright notice is kept unchanged in [LICENSE](LICENSE). The figures in `media/`
come from the upstream project. This fork is not affiliated with or endorsed by the original authors.

Earlier community work on Ollama support for Agent Laboratory includes upstream
[PR #76](https://github.com/SamuelSchmidgall/AgentLaboratory/pull/76) ("feat: ollama integration", Aayush Chaudhary,
2025). This fork's Ollama backend was written separately and does not reuse its code.

AI assistance: most of this fork's code and documentation was written with the help of an AI coding assistant (Claude
Code), and every change was reviewed and tested by the maintainer.

## Citation

If you use this code, please cite the original work ([CITATION.cff](CITATION.cff) has the same reference in machine-readable form):

```bibtex
@misc{schmidgall2025agentlaboratoryusingllm,
      title={Agent Laboratory: Using LLM Agents as Research Assistants},
      author={Samuel Schmidgall and Yusheng Su and Ze Wang and Ximeng Sun and Jialian Wu and Xiaodong Yu and Jiang Liu and Michael Moor and Zicheng Liu and Emad Barsoum},
      year={2025},
      eprint={2501.04227},
      archivePrefix={arXiv},
      primaryClass={cs.HC},
      url={https://arxiv.org/abs/2501.04227},
}
```

AgentRxiv, which is kept in this fork:

```bibtex
@misc{schmidgall2025agentrxiv,
      title={AgentRxiv: Towards Collaborative Autonomous Research},
      author={Samuel Schmidgall and Michael Moor},
      year={2025},
      eprint={2503.18102},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2503.18102},
}
```
