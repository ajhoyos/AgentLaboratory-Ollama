# Agent Laboratory → Local Ollama: Implementation Plan

Repo: https://github.com/SamuelSchmidgall/AgentLaboratory (last upstream commit: Aug 2025)
Goal: run the full pipeline (lit review → plan → data prep → experiments → report) with models served by Ollama, no API key required. Optional hybrid mode uses only Anthropic models for selected phases.

---

## 0. What the code audit found

The port is small because almost every LLM call funnels through one function, but there are a few traps:

| Location | Issue | Fix |
|---|---|---|
| `inference.py::query_model` | Giant `if/elif` on `model_str`. An unknown name never assigns `answer`, the exception is swallowed, it retries 5× and dies with a misleading `"Max retries: timeout"`. | Add an `ollama:` prefix branch that routes to Ollama's OpenAI-compatible endpoint. |
| `inference.py` (top) | Raises `"No API key provided"` if no OpenAI/Anthropic key; imports `anthropic` and `google.generativeai` unconditionally. | Skip the key check for `ollama:*` models; make cloud SDK imports lazy. |
| `inference.py` cost tracking | `tiktoken.encoding_for_model("ollama:...")` fails; cost map has no entry. | Use `cl100k_base` as approximate counter, cost = 0 for local models. |
| `ai_lab_repo.py` ~L747 | `ValueError` if neither `OPENAI_API_KEY` nor `DEEPSEEK_API_KEY` is set. | Allow running when backend starts with `ollama:`. |
| `ai_lab_repo.py` ~L636 | AgentRxiv summaries hardcode `model_str="gpt-4o-mini"` and send the **full PDF text** as the prompt. | Use the configured lit-review backend; truncate PDF text to fit `num_ctx`. |
| `ai_lab_repo.py` L13, L681, L683 | Defaults: `o3-mini` backbone, `gpt-4o-mini` lit review. | Defaults read from YAML; document Ollama values. |
| `agents.py` constructors | Default `model="gpt4omini"`. | Harmless if config always passes a model, but change defaults to avoid silent cloud calls. |
| `utils.py::query_gpt4omini / query_gpt4o / query_deepseekv3` | Helpers that the *generated experiment code* is told to call (see `experiment_configs/*.yaml` task notes). | Add `query_local(prompt, system, temperature)` and reference it in your task notes. |
| `tools.py::execute_code` | Runs LLM-generated code with `exec()` in a subprocess on your machine. | Run the whole thing inside a container or at least a dedicated venv/user. |
| Agent output parsing (`extract_prompt`, `extract_json_between_markers`, ```` ```EDIT N M ```` / ```` ```REPLACE ```` commands) | Strict formatting that small/medium local models break often. Reasoning models (Qwen3, DeepSeek-R1 distills) also emit `<think>…</think>` blocks. | Strip think blocks before parsing; add a format-repair retry; prefer models that follow instructions well. |

Line numbers are from the Aug 2025 commit and may shift.

---

## 1. Environment setup (local machine)

1. Install Ollama and pull candidate models. Size to your VRAM (rough Q4 sizes):
   - ~24 GB VRAM: `qwen3-coder:30b` (MoE, fast), `qwen3.8:27b`, `qwen3:32b`
   - ~48 GB+ / multi-GPU: `qwen3:235b` quantized, `llama3.3:70b`
   - Check current tags at ollama.com/library before pulling; the landscape moves fast.
2. **Raise the context window.** Ollama's default context is small and it silently truncates long prompts, which breaks the paper-solver and lit review. Set it globally:
   ```bash
   export OLLAMA_CONTEXT_LENGTH=65536   # 16k minimum; this machine uses 64k (section 1b)
   ollama serve
   ```
   Or create per-model Modelfiles with `PARAMETER num_ctx 32768`. If Ollama runs as a systemd service (the Linux installer's default), set it in the service override instead (section 1b), together with `OLLAMA_KEEP_ALIVE`; a shell `export` doesn't reach the service.
3. Sanity check the OpenAI-compatible endpoint:
   ```bash
   curl http://localhost:11434/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"qwen3-coder:30b","messages":[{"role":"user","content":"hi"}]}'
   ```
4. Clone and isolate:
   ```bash
   git clone https://github.com/SamuelSchmidgall/AgentLaboratory.git
   cd AgentLaboratory && git checkout -b ollama-support
   python -m venv .venv && source .venv/bin/activate
   # install the torch build for your GPU first and pin it in constraints-rocm.txt (see requirements-local.txt)
   pip install -r requirements-local.txt -c constraints-rocm.txt
   # LaTeX only if you want PDFs: sudo apt install texlive-full (or set compile-latex: False)
   ```
   Strongly consider running inside Docker (GPU passthrough) because of the `exec()` issue above.

---

## 1b. Hardware-specific: ASUS Turbo Radeon AI Pro R9700 (32 GB, RDNA4, gfx1201)

**Driver/OS**
- Use Linux (Ubuntu 24.04 HWE) with ROCm 7.2.x, which officially lists gfx1201. Verify with `rocminfo | grep gfx1201` and `rocm-smi`.

**Ollama on this card**
- Known issue: Ollama ships its own ROCm libraries, and some builds lack gfx1201 kernels → GPU discovery stalls and Ollama silently falls back to CPU. Check with `ollama ps` (should say `100% GPU`) and the server log.
- Workaround if it falls back: enable Ollama's Vulkan backend.
- **Set ALL Ollama env vars on the systemd service, not your shell** (this also applies to `OLLAMA_CONTEXT_LENGTH` from section 1):
  ```bash
  sudo systemctl edit ollama
  # add:
  [Service]
  Environment="OLLAMA_VULKAN=1"          # only if ROCm path falls back to CPU
  Environment="OLLAMA_CONTEXT_LENGTH=65536"
  Environment="OLLAMA_MAX_LOADED_MODELS=1"
  Environment="OLLAMA_FLASH_ATTENTION=1"
  Environment="OLLAMA_KV_CACHE_TYPE=q8_0" # halves KV-cache VRAM at 64k ctx
  Environment="OLLAMA_KEEP_ALIVE=30m"     # keep the model loaded across copilot pauses
  sudo systemctl daemon-reload && sudo systemctl restart ollama
  ```
  On this machine the settings live in three drop-ins under `/etc/systemd/system/ollama.service.d/`: `agentlab.conf` (MAX_LOADED_MODELS, CONTEXT_LENGTH=65536, FLASH_ATTENTION, KV_CACHE_TYPE), `keepalive.conf` (KEEP_ALIVE=30m) and `override.conf` (`OLLAMA_HOST=0.0.0.0`, which makes Ollama listen on every interface without authentication; use `127.0.0.1` unless another machine needs it).
- **Keep-alive:** Ollama unloads an idle model after 5 minutes by default. In copilot mode the run waits at `input()` prompts, and long experiment code may not call the model for a while; either way the model unloads and the next call pays a reload (~20 GB from disk). `OLLAMA_KEEP_ALIVE=30m` keeps it loaded across those pauses; the trade-off is that VRAM stays occupied for up to 30 minutes after a run ends (`ollama stop <model>` frees it early). Check it took effect:
  ```bash
  systemctl show ollama --property=Environment   # should list OLLAMA_KEEP_ALIVE=30m
  ollama ps                                       # UNTIL should read ~30 minutes from now after a call
  ```
- Fallback runtime if Ollama stays unreliable: `llama.cpp`'s `llama-server` built with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201` (or its Vulkan build). It also exposes an OpenAI-compatible `/v1` endpoint, so the code from section 2.1 works unchanged by pointing `OLLAMA_BASE_URL` at it.

**Model shortlist for 32 GB** (approximate Q4 weights; KV cache at 32k ctx adds a few GB; check ollama.com/library for newer tags)
| Role | Model | ~VRAM | Why |
|---|---|---|---|
| Start here (all phases) | `qwen3-coder:30b` | ~19 GB | MoE with ~3B active params → fast; strong at code edits (mle-solver) and format following |
| Plan / interpretation / writing | `qwen3.8:27b` (dense) | ~17 GB | Thinking toggle; 65/65 format compliance with thinking on and off; thinking off is ~3× faster (paper-solver EDIT 137 s → 7 s) |
| Max quality, slower | `qwen3:32b` (dense) | ~20 GB | Better long-form writing, but noticeably slower decode |
Avoid 70B-class models: they won't fit with useful context and will spill to CPU.

**VRAM sharing with the experiments (important)**
The mle-solver runs PyTorch code on the same GPU. With a ~20 GB model + KV cache loaded, the experiment gets little VRAM and will OOM.
- In `tools.py::execute_code`, before running generated code, unload the model:
  `requests.post(f"{OLLAMA_HOST}/api/generate", json={"model": name, "keep_alive": 0})`
  The next agent call reloads it (a few seconds from NVMe).
  *Status: not implemented; nothing in the pipeline unloads models. If added, make it opt-in via YAML (default off): it only helps PyTorch training tasks, and for tasks whose experiment code calls `query_local` (e.g. MATH) it would force a model reload on every call.*
- Install PyTorch's ROCm build matching your ROCm version and verify `torch.cuda.is_available()` and `torch.cuda.get_device_name(0)`. The easiest isolated route is the `rocm/pytorch` Docker image with `--device=/dev/kfd --device=/dev/dri --group-add video`, which also solves the `exec()` sandboxing concern.
- Keep experiment tasks small (toy datasets, few epochs) via task notes, at least until the pipeline is stable.

---

## 2. Code changes (in order)

### Step 2.1 — Ollama branch in `query_model`
- Convention: `llm-backend: "ollama:qwen3-coder:30b"`.
- New branch at the top of the `try`:
  ```python
  if model_str.startswith("ollama:"):
      local_name = model_str.split("ollama:", 1)[1]
      client = OpenAI(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                      api_key="ollama")  # any non-empty string
      messages = [{"role": "system", "content": system_prompt},
                  {"role": "user", "content": prompt}]
      kwargs = {"model": local_name, "messages": messages}
      if temp is not None: kwargs["temperature"] = temp
      answer = client.chat.completions.create(**kwargs).choices[0].message.content
      answer = strip_think(answer)
  ```
- `strip_think`: remove `<think>...</think>` (and an unterminated leading `<think>` block).
- Bypass the API-key check when `model_str.startswith("ollama:")`.
- Add an explicit `else: raise UnknownModelError(f"Unknown model {model_str}")` (a `ValueError` subclass) so unknown names fail loudly instead of retrying, and add `except UnknownModelError: raise` before the generic `except Exception`. A plain `raise` inside the `try` is caught by that generic handler and retried 5×, ending in the same misleading `"Max retries: timeout"`.
- Increase `timeout`/`tries` defaults for local (generation can take minutes; current backoff is 5 s).

### Step 2.2 — Remove hard cloud dependencies
- Lazy-import `anthropic` and `google.generativeai` inside their branches (also in `utils.py`).
- Relax the key check in `ai_lab_repo.py` main.
- Replace the hardcoded `"gpt-4o-mini"` in the AgentRxiv summary call with the lit-review backend and truncate `pdf_text` (e.g. first ~12k tokens).
- Change agent constructor defaults to `None` and fail if no model is given.

### Step 2.3 — Token accounting
- For `ollama:*`, count with `cl100k_base`, record tokens, cost 0. Keep the token log: it's useful for comparing models.

### Step 2.4 — Robust output parsing
- Wrap the command-extraction points (agents' `extract_prompt` usage, mle-solver's EDIT/REPLACE parsing, reviewer JSON parsing) with: strip think tags → try parse → on failure, one "repair" call ("Your previous answer did not follow the required format. Reply ONLY with …").
- Log every malformed response to a file; this is your main debugging signal.

### Step 2.5 — Local helper for generated experiments
- In `utils.py` add `query_local(prompt, system, temperature=0.0, model=None)` hitting Ollama.
- In your YAML task notes, tell agents to use `query_local` instead of `query_gpt4omini` when the experiment itself needs an LLM.
- Note: if the experiments use the same GPU as the agent model, they will compete for VRAM. Either use a second GPU, a smaller model for experiments, or `OLLAMA_MAX_LOADED_MODELS` / `keep_alive` tuning.

### Step 2.6 — Per-phase model mapping (high value)
`ai_lab_repo.py` maps each subtask (`literature review`, `plan formulation`, `data preparation`, `running experiments`, `results interpretation`, `report writing`, `report refinement`) to a backend. (Upstream used the key `paper refinement`, which never matched the `report refinement` subtask, so that subtask silently fell back to `o3-mini`; fixed in 2.2.) The YAML sets it per subtask, with an optional thinking setting for Ollama reasoning models:
```yaml
llm-backend: "ollama:qwen3-coder:latest"   # fallback for subtasks not listed
think: default                             # optional default for all subtasks: on | off | default
phase-backends:
  literature review:      "ollama:qwen3-coder:latest"
  plan formulation:       {model: "ollama:qwen3.8:27b", think: on}
  data preparation:       "ollama:qwen3-coder:latest"
  running experiments:    "ollama:qwen3-coder:latest"
  results interpretation: {model: "ollama:qwen3.8:27b", think: on}
  report writing:         {model: "ollama:qwen3.8:27b", think: off}
  report refinement:      {model: "ollama:qwen3.8:27b", think: on}
```
- **Validated at startup**, before the research-topic prompt: an unknown subtask name fails with a suggestion (`Unknown phase 'plan formulaton' ... Did you mean 'plan formulation'?`), an `ollama:` model that isn't pulled fails, and `think: on` fails for a model without Ollama's `thinking` capability (e.g. `qwen3-coder`, which rejects it with HTTP 400).
- **Thinking precedence** for an Ollama call: an explicit `think=` argument (used for scoring overrides and `query_local`) > the current subtask's setting (thread-local, so parallel labs don't interfere) > the `OLLAMA_THINK` env var > the model default. `on`/`off` are sent as `reasoning_effort: high`/`none` on the OpenAI-compatible endpoint.
- `lit-review-backend` (AgentRxiv summaries) defaults to the literature-review model; `query_local` in generated experiment code defaults to the running-experiments model and thinking (`AGENTLAB_LOCAL_MODEL`, `AGENTLAB_LOCAL_THINK`).

Two models that don't fit in VRAM together (e.g. qwen3-coder 18 GB + qwen3.8:27b 17 GB on 32 GB) are fine as long as each subtask uses one model: Ollama swaps only at subtask boundaries.

### Step 2.7 — Optional hybrid mode (local + Anthropic API)
**Default is 100% local: sections 1–2.6 and the validation in section 3 make zero API calls.** Hybrid is opt-in, per phase, and the only cloud provider is Anthropic.

Principle: **local for volume, Anthropic for judgment and long context.**

Estimated LLM calls per run (default config: 5 lit-review papers, `mlesolver-max-steps: 3`, `papersolver-max-steps: 1`). These are estimates from reading the code; the dry-run in 3.0 measures the real numbers.

| Phase | Backend | Est. calls / run | Est. input tokens per call | Why |
|---|---|---|---|---|
| literature review | local | ~10–20 | 2–6k | Many calls, low difficulty |
| plan formulation | **Anthropic `claude-sonnet-5-5`** | ~4–12 | 3–8k | Few calls, highest leverage |
| data preparation | local coder | ~5–20 | 3–8k | Code-heavy, data stays local |
| running experiments (mle-solver) | local coder | ~15–40 | 4–10k | Most calls; code/results never leave your machine |
| results interpretation | **Anthropic `claude-sonnet-5-5`** | ~4–10 | 5–10k | Where hallucinated conclusions start |
| report writing (paper-solver) | **Anthropic `claude-sonnet-5-5`** | ~30–45 | 10–25k | Longest prompts, overflow risk, biggest quality gap |
| reviewers + paper scoring | **Anthropic `claude-haiku-5-5`** | ~15–20 (inside report writing) + 3 | 10–20k | Scoring calls; cheap tier is enough |
| **Total to Anthropic** | | **~55–90 calls** | **≈0.6–1.2M input, ≈0.08–0.15M output tokens** | |

Per-run cost ≈ (input MTok × input price) + (output MTok × output price), summed per model. Get current prices from https://claude.com/pricing and plug them into the YAML `prices` table (2.8). Report writing dominates the bill, matching the original paper, where it was the costliest phase.

Code work:
- Generalize prefix routing from 2.1 to two providers only: `ollama:<name>` and `anthropic:<model-id>`. Pass the model id straight through; delete the OpenAI/DeepSeek/Gemini branches (or leave them unreachable) to avoid accidental paid calls.
- Rewrite the Anthropic branch: it hardcodes `claude-3-5-sonnet-latest`, omits the required `max_tokens`, and the upstream `requirements.txt` (deleted in this fork) pinned `anthropic==0.39.0`. Add a current SDK to `requirements-local.txt` when hybrid mode is built, read `ANTHROPIC_API_KEY` from env, set `max_tokens` (e.g. 8192 for paper sections).
- Prompt caching: paper-solver and reviewer calls resend the same large system prompt (plan + lit review + results + current paper) many times. Mark it with `cache_control: {"type": "ephemeral"}`; cached reads are billed at a fraction of normal input.
- `ai_lab_repo.py` ~L154–155: phases missing from `phase_models` silently fall back to `DEFAULT_LLM_BACKBONE = "o3-mini"` (an OpenAI call). Make the fallback the YAML `llm-backend`.
- `mlesolver.py` ~L477: `get_score(...)` is called without `REWARD_MODEL_LLM` (the kwarg was misplaced into the `print` on the next line), so it raises. Fix it.
- YAML keys `reward-model` (mle-solver/paper-solver scoring) and `review-model` (ReviewersAgent) exist (string or `{model, think}`), so scoring can use Haiku while generation uses Sonnet or local. **Both default to the model of the loop they score in** (running experiments, report writing, report refinement). Setting a different *local* model makes Ollama swap models on every scoring call inside the loop, so only override locally when both fit in VRAM.
- AgentRxiv full-PDF summaries (~L636): route to the lit-review backend; truncate when local.
- Experiment code helper stays local (`query_local`, 2.5); remove `query_gpt4omini` references from task notes.

Example YAML:
```yaml
llm-backend: "ollama:qwen3-coder:30b"     # fallback for any unlisted phase
phase-backends:
  literature review:      {model: "ollama:qwen3.8:27b", think: off}
  plan formulation:       "anthropic:claude-sonnet-5-5"
  data preparation:       "ollama:qwen3-coder:30b"
  running experiments:    "ollama:qwen3-coder:30b"
  results interpretation: "anthropic:claude-sonnet-5-5"
  report writing:         "anthropic:claude-sonnet-5-5"
reward-model: "anthropic:claude-haiku-5-5"   # optional; default = the scored loop's own model
review-model: "anthropic:claude-haiku-5-5"   # optional; default = the report-refinement model
max-budget-usd: 5.00
```
To go fully local, just set every entry to an `ollama:` model; no Anthropic key needed.

### Step 2.8 — Hard caps + budget guard (do this before the first API call)
The code has loops that can run away, which is harmless locally but costly on an API:
- Dialogue phases (plan, data prep, interpretation) loop up to `max_steps`, hardcoded to **100**, with ~2 calls per turn. Add a YAML `max-dialogue-steps` (e.g. 10).
- `PaperSolver.solve()` and `MLESolver.solve()` use `while True` until an edit gets a score. If the model keeps producing bad commands, they never stop. Add `max-attempts-per-step` (e.g. 6).
- Keep `review_total_steps = 0` (the default) so reviewer feedback never restarts the whole pipeline; a restart roughly doubles the bill.

Budget guard:
- In `query_model`, after each Anthropic call, read `usage.input_tokens`, `usage.output_tokens` and cache fields from the response, compute spend with the YAML `prices` table, and raise `BudgetExceeded` when spend crosses `max-budget-usd`. Save state first so the run resumes.
- Log calls, tokens and USD per phase to `costs.csv`.
- Set a monthly spend limit in the Anthropic Console as a second net.
- Other levers: `papersolver-max-steps: 1`, fewer lit-review papers, `copilot-mode: True` (you can stop bad runs early).

**Privacy note:** in hybrid mode, your research idea, plan, results and draft paper go to Anthropic's API; code and data stay local. For unpublished ideas you can stay 100% local.

---

## 3. Validation (incremental, cheapest first)

0. **Cost dry-run:** run the full pipeline 100% local first with token and call logging (2.3). Multiply each phase's tokens by current Anthropic prices to get a real per-run estimate *before* switching any phase to the API. Note: local tokenizers count slightly differently from Claude's, so treat it as ±20%.

1. **Unit smoke test:** `python -c "from inference import query_model; print(query_model('ollama:qwen3-coder:latest','Say hi','You are helpful'))"`.
2. **Format compliance test:** a small script that sends each agent's real system prompt + a toy task and checks that the expected command block parses. Run it per candidate model and record pass rate. This is the single best predictor of whether a model will survive the full pipeline.
3. **mle-solver alone:** a tiny task (e.g. logistic regression on a sklearn toy dataset), `mlesolver-max-steps: 3`.
4. **Full pipeline, minimal config:** `num-papers-lit-review: 2`, `papersolver-max-steps: 1`, `compile-latex: False`, `copilot-mode: True` so you can intervene.
5. **Real topic:** one of your own research questions (small, well-scoped, fast-to-train experiment).

Track per run: wall time, tokens in/out per phase, number of parse failures, number of code-repair loops, and whether the final report's numbers match the actual experiment logs.

---

## 4. Expectations and risks

- **Quality:** in the original paper, even GPT-4o/o1-class backends produced papers that human reviewers scored well below NeurIPS acceptance. Local models will be weaker, especially at mle-solver code editing and long LaTeX generation. Treat the output as a draft/prototype generator, used in co-pilot mode, not an autonomous researcher.
- **Runtime:** the paper reports ~20–100 min per workflow on API models. Expect several hours locally depending on GPU and model size.
- **Context overflow** is the most common silent failure; watch for it first when results look incoherent.
- **Security:** generated code runs with your user's permissions. Containerize.
- **Upstream drift:** the repo isn't heavily maintained; keep your changes in a clean branch/fork with small commits.

---

## 5. Kickoff prompt for Claude Code

Paste this into Claude Code from the repo root:

> Read `inference.py`, `utils.py`, `ai_lab_repo.py`, `agents.py`, `mlesolver.py`, `papersolver.py` and `tools.py`. Implement local Ollama support following `agentlab_ollama_plan.md` (sections 2.1–2.8), one step per commit. Use Ollama's OpenAI-compatible endpoint at `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`) with an `ollama:` model prefix. Support only `ollama:` and `anthropic:` backends; remove or disable OpenAI/DeepSeek/Gemini paths. Implement the hard caps and budget guard (2.8) before any `anthropic:` call. After each step, run the smoke test from section 3.1 against `ollama:<MODEL I HAVE PULLED>`. Then write `scripts/format_compliance.py` (section 3.2) and run it.

Put the plan file in the repo root (or a `CLAUDE.md`) so it stays in Claude Code's context across sessions.
