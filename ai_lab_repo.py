import threading
from agents import *
from copy import copy
from pathlib import Path
from datetime import date
from common_imports import *
from mlesolver import MLESolver
import argparse, pickle, yaml, difflib, requests, hashlib
from inference import parse_think, set_thread_think, set_thread_phase, ollama_api_base, check_model_backend, resolve_think as inference_think

GLOBAL_AGENTRXIV = None
DEFAULT_LLM_BACKBONE = "ollama:qwen3-coder:latest"
# every run gets its own folder here; previous runs are never deleted
RUNS_DIR = os.path.join("results", "runs")
AGENTRXIV_SUMMARY_MAX_TOKENS = 12000

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# research phases and their subtasks, in execution order; subtask names are the keys of phase-backends
PHASES = [
    ("literature review", ["literature review"]),
    ("plan formulation", ["plan formulation"]),
    ("experimentation", ["data preparation", "running experiments"]),
    ("results interpretation", ["results interpretation", "report writing", "report refinement"]),
]
SUBTASKS = [_subtask for _, _subtasks in PHASES for _subtask in _subtasks]
_UNSET = object()


def parse_model_entry(entry, where):
    """
    A model entry is "provider:model" or {model: "provider:model", think: on|off|default}
    @return: (model, think) where think is True/False/None, or _UNSET if the entry does not set it
    """
    if isinstance(entry, str): return entry, _UNSET
    if isinstance(entry, dict) and isinstance(entry.get("model"), str) and set(entry) <= {"model", "think"}:
        try: return entry["model"], parse_think(entry["think"]) if "think" in entry else _UNSET
        except ValueError as e: raise ValueError(f"{where}: {e}")
    raise ValueError(f"{where}: expected a model string or {{model: ..., think: on|off|default}}, got {entry!r}")


def resolve_phase_config(llm_backend, phase_backends=None, default_think=None):
    """
    Per-subtask models and thinking settings from the YAML; subtasks not listed use llm-backend and the default think.
    @return: (dict, dict) subtask -> model string, subtask -> True/False/None (None = model default)
    """
    try: default_think = parse_think(default_think)
    except ValueError as e: raise ValueError(f"think: {e}")
    phase_backends = phase_backends or dict()
    if not isinstance(phase_backends, dict): raise ValueError("phase-backends must map phase names to models")
    for _name in phase_backends:
        if _name not in SUBTASKS:
            close = difflib.get_close_matches(str(_name), SUBTASKS, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(f"Unknown phase '{_name}' in phase-backends.{hint} Valid phases: {', '.join(SUBTASKS)}")
    models, thinks = dict(), dict()
    for _subtask in SUBTASKS:
        model, think = parse_model_entry(phase_backends.get(_subtask, llm_backend), f"phase-backends.{_subtask}")
        models[_subtask] = model
        thinks[_subtask] = default_think if think is _UNSET else think
    return models, thinks


def resolve_override(entry, key):
    """
    Optional scoring-model override (reward-model / review-model).
    @return: None if unset, else (model, think); an override without its own think uses its model's default,
             not the subtask's setting, since the subtask's model may differ
    """
    if not entry: return None
    model, think = parse_model_entry(entry, key)
    return model, ("default" if think is _UNSET else think)


class _Tee:
    """File-like object that writes to a terminal stream and to the run's log file."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, data):
        self.stream.write(data)
        self.log.write(data)
        return len(data)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_run_dir(config_path, header_lines, run_root=None, variant=None):
    """
    Create results/runs/<timestamp>_<config name>[_<variant>]/, copy the config into it, and tee stdout/stderr into its
    run.log. With run_root (a resume), append to that run's run.log instead.
    @return: (str) the run folder
    """
    if run_root is not None:
        log = open(os.path.join(run_root, "run.log"), "a", buffering=1)
        sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
        print(f"\n{'=' * 80}\nRun folder: {run_root} (resumed {time.strftime('%Y-%m-%d %H:%M:%S')})")
        for _line in header_lines: print(_line)
        return run_root
    name = os.path.splitext(os.path.basename(config_path))[0] + (f"_{variant}" if variant else "")
    run_root = os.path.join(RUNS_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_{name}")
    suffix = 1
    while os.path.exists(run_root if suffix == 1 else f"{run_root}_{suffix}"): suffix += 1
    if suffix > 1: run_root = f"{run_root}_{suffix}"
    os.makedirs(run_root)
    shutil.copyfile(config_path, os.path.join(run_root, "config.yaml"))
    log = open(os.path.join(run_root, "run.log"), "a", buffering=1)
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
    print(f"Run folder: {run_root}")
    for _line in header_lines: print(_line)
    return run_root


class StopAfterSubtask(Exception):
    """Raised after --stop-after's subtask is finished and saved; run_research turns it into a clean stop."""


# exit codes of ai_lab_repo.py besides 0: 3 = a fork changed its source run, 4 = short literature review,
# 5 = the next subtask has placeholder task notes
EXIT_SHORT_REVIEW = 4
EXIT_PLACEHOLDER_NOTES = 5
# a task note starting with this marks a subtask whose real notes are not written yet: the run stops before it
PLACEHOLDER_NOTE = "PLACEHOLDER:"


def is_placeholder(note):
    return str(note.get("note", "")).lstrip().startswith(PLACEHOLDER_NOTE)


def placeholder_subtasks(notes):
    """Subtasks (in run order) that have a placeholder task note."""
    return [_s for _s in SUBTASKS if any(_s in _n["phases"] and is_placeholder(_n) for _n in notes)]


def refresh_placeholder_notes(lab, notes):
    """
    On a resume or fork: for each unfinished subtask whose saved notes hold a placeholder, replace that subtask's saved
    notes by the YAML's (notes), in the lab and all its agents. Other notes stay as saved.
    @return: (list) the subtasks whose notes were replaced
    """
    stale = [_s for _s in placeholder_subtasks(lab.notes) if not lab.phase_status.get(_s)]
    if not stale: return []
    kept = [_n for _n in lab.notes if not any(_s in _n["phases"] for _s in stale)]
    fresh = [_n for _n in notes if any(_s in _n["phases"] for _s in stale) and _n not in kept]
    new_notes = kept + fresh
    lab.notes = new_notes
    for _agent in (lab.phd, lab.postdoc, lab.professor, lab.ml_engineer, lab.sw_engineer, lab.reviewers):
        if hasattr(_agent, "notes"): _agent.notes = new_notes
    return stale


class HaltRun(Exception):
    """Raised before a subtask that must not run; the state is already saved. run_research exits with code."""
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def check_subtask_name(name, where):
    """Fail with a close-match hint if name is not a subtask; returns name."""
    if name in SUBTASKS: return name
    close = difflib.get_close_matches(str(name), SUBTASKS, n=1)
    hint = f" Did you mean '{close[0]}'?" if close else ""
    raise ValueError(f"Unknown subtask '{name}' in {where}.{hint} Valid subtasks: {', '.join(SUBTASKS)}")


def run_research(lab):
    """
    lab.perform_research(), stopping cleanly at --stop-after; a HaltRun exits the process with its code (a fork's
    checksum check still runs in its finally block).
    @return: (bool) True if the run stopped early at lab.stop_after
    """
    try: lab.perform_research()
    except StopAfterSubtask as e:
        print(f"Stopped after '{e}' (--stop-after); state saved in {lab.lab_dir}")
        return True
    except HaltRun as e:
        print(e.message)
        sys.exit(e.code)
    return False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for _chunk in iter(lambda: f.read(1 << 20), b""): h.update(_chunk)
    return h.hexdigest()


def tree_manifest(root):
    """{path relative to root: sha256} for every file under root."""
    out = dict()
    for _dir, _, _files in os.walk(root):
        for _f in _files:
            _p = os.path.join(_dir, _f)
            out[os.path.relpath(_p, root)] = sha256_file(_p)
    return out


def manifest_diff(before, after):
    """Files changed, added or removed between two tree_manifest results (all empty when identical)."""
    return {"changed": sorted(_k for _k in before.keys() & after.keys() if before[_k] != after[_k]),
            "added": sorted(after.keys() - before.keys()), "removed": sorted(before.keys() - after.keys())}


def fork_source(path):
    """The source lab folder for --fork-from (a lab folder or its state.pkl)."""
    lab_dir = path if os.path.isdir(path) else os.path.dirname(path)
    if not os.path.isfile(os.path.join(lab_dir, "state.pkl")): raise ValueError(f"--fork-from: no state.pkl in {lab_dir}")
    return os.path.normpath(lab_dir)


def fork_lab(source_lab, run_root):
    """
    Copy a saved lab into run_root/<same lab folder name>/ and load the copy. Only state.pkl, src/, tex/ and the
    figures are copied (no logs); the source is only read.
    @return: (LaboratoryWorkflow) the copied lab, with lab_dir set to the new folder
    """
    lab_dir = os.path.join(run_root, os.path.basename(source_lab))
    os.makedirs(lab_dir)
    shutil.copyfile(os.path.join(source_lab, "state.pkl"), os.path.join(lab_dir, "state.pkl"))
    for _sub in ("src", "tex"):
        if os.path.isdir(os.path.join(source_lab, _sub)): shutil.copytree(os.path.join(source_lab, _sub), os.path.join(lab_dir, _sub))
        else: os.makedirs(os.path.join(lab_dir, _sub))
    for _fig in os.listdir(source_lab):
        if _fig.startswith("Figure_") and _fig.endswith(".png"): shutil.copyfile(os.path.join(source_lab, _fig), os.path.join(lab_dir, _fig))
    lab, _ = load_lab_state(os.path.join(lab_dir, "state.pkl"))
    lab.lab_dir = lab_dir
    return lab


def apply_fork_overrides(lab, agent_models, phase_think, reward_model, review_model):
    """
    A fork runs its unfinished subtasks with the YAML's models: phase-backends (model and think), reward-model and
    review-model replace the saved lab's. Finished subtasks keep their recorded models.
    @return: (list) one line per change, for run.log and fork.json
    """
    changes = []
    lab.phase_think = getattr(lab, "phase_think", None) or dict()
    for _s in SUBTASKS:
        if lab.phase_status.get(_s): continue
        old = (lab.phase_models.get(_s), lab.phase_think.get(_s))
        lab.phase_models[_s] = agent_models[_s]
        lab.phase_think[_s] = phase_think[_s]
        if isinstance(lab.model_backbone, dict) and lab.model_backbone is not lab.phase_models: lab.model_backbone[_s] = agent_models[_s]
        if old != (agent_models[_s], phase_think[_s]):
            changes.append(f"{_s}: {old[0]} (think {old[1]}) -> {agent_models[_s]} (think {phase_think[_s]})")
    for _attr, _new in (("reward_model", reward_model), ("review_model", review_model)):
        old = getattr(lab, _attr, None)
        setattr(lab, _attr, _new)
        if old != _new: changes.append(f"{_attr}: {old} -> {_new}")
    return changes


def review_record(lab, reviews_agent):
    """One refinement round's reviews, with the hashes score_papers.py uses to reuse them."""
    sha = lambda _t: hashlib.sha256((_t or "").encode()).hexdigest()
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": reviews_agent.model,
            "think": inference_think(getattr(reviews_agent, "think", None)),
            "report_sha256": sha(lab.phd.report), "plan_sha256": sha(lab.phd.plan),
            "reviews": getattr(reviews_agent, "last_reviews", [])}


def restore_figures(lab_dir):
    """A saved lab's figures replace whatever is in the working directory."""
    saved_figs = [_f for _f in os.listdir(lab_dir) if _f.startswith("Figure_") and _f.endswith(".png")]
    if saved_figs:
        remove_figures()
        for _fig in saved_figs: shutil.copy(os.path.join(lab_dir, _fig), ".")
    print(f"Restored figures from {lab_dir}: {', '.join(sorted(saved_figs)) or 'none saved'}")


def set_lab_logs(lab_dir):
    """Per-call, malformed-response, paper-source and literature-review logs go to the lab's folder."""
    os.environ["AGENTLAB_CALL_LOG"] = os.path.join(lab_dir, "calls.jsonl")
    os.environ["AGENTLAB_MALFORMED_LOG"] = os.path.join(lab_dir, "malformed_responses.jsonl")
    os.environ["AGENTLAB_SOURCES_LOG"] = os.path.join(lab_dir, "sources.jsonl")
    os.environ["AGENTLAB_LIT_LOG"] = os.path.join(lab_dir, "lit_review.jsonl")


def log_lit_review(record):
    """Append one literature-review event (summary, full_text, add_paper) to $AGENTLAB_LIT_LOG (JSONL); no-op when unset."""
    path = os.getenv("AGENTLAB_LIT_LOG")
    if not path: return
    with open(path, "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": os.getenv("AGENTLAB_PHASE"), **record}) + "\n")


def load_lab_state(path):
    """
    Unpickle a saved LaboratoryWorkflow from a state.pkl or the lab folder holding it
    @return: (LaboratoryWorkflow, str) the lab and the state file
    """
    if os.path.isdir(path): path = os.path.join(path, "state.pkl")
    with open(path, "rb") as f: lab = pickle.load(f)
    if not getattr(lab, "lab_dir", None) or not os.path.isdir(lab.lab_dir):
        raise ValueError(f"{path}: saved lab folder {getattr(lab, 'lab_dir', None)!r} not found (run from the repo root)")
    return lab, path


def configure_experiment_model(agent_models, phase_think):
    """
    query_local() in generated experiment code uses the running-experiments model and thinking, which is already
    loaded in VRAM, so Ollama does not swap models per question. $AGENTLAB_LOCAL_MODEL / $AGENTLAB_LOCAL_THINK still override.
    """
    exp_model, exp_think = agent_models["running experiments"], phase_think["running experiments"]
    if exp_model.startswith("ollama:"):
        os.environ.setdefault("AGENTLAB_LOCAL_MODEL", exp_model.split("ollama:", 1)[1])
        if exp_think is not None: os.environ.setdefault("AGENTLAB_LOCAL_THINK", "on" if exp_think else "off")


# subtasks that plan, write or describe the experiments and so must name the model they run on
EXPERIMENT_MODEL_NOTE_PHASES = ["plan formulation", "data preparation", "running experiments", "results interpretation", "report writing"]


def experiment_model_note():
    """
    Task note naming the model query_local() actually uses (set by configure_experiment_model), so the plan and the
    report do not invent one. None when experiments do not run on a local model.
    """
    model = os.getenv("AGENTLAB_LOCAL_MODEL")
    if not model: return None
    think = {"on": "on", "off": "off"}.get(os.getenv("AGENTLAB_LOCAL_THINK", "").lower(), "model default")
    return {"phases": list(EXPERIMENT_MODEL_NOTE_PHASES),
            "note": f"All experiments use the local model {model} (served by Ollama; thinking {think}), called through query_local(). "
                    f"It is the only model used in the experiments: name it exactly when describing the experimental setup and results, "
                    f"and do not name or plan for any other model (e.g. Llama, Mistral or GPT)."}


def validate_ollama_models(entries):
    """
    Fail at startup if an ollama model is not pulled, or thinking is on for a model without the thinking capability.
    @param entries: list of (label, model, think)
    """
    capabilities = dict()
    for label, model, think in entries:
        if not model.startswith("ollama:"): continue
        tag = model.split("ollama:", 1)[1]
        if tag not in capabilities:
            try: resp = requests.post(f"{ollama_api_base()}/api/show", json={"model": tag}, timeout=30)
            except requests.RequestException as e:
                raise RuntimeError(f"Cannot reach Ollama at {ollama_api_base()} ({e}). Is `ollama serve` running?")
            if resp.status_code == 404: raise ValueError(f"{label}: model '{tag}' is not available; run `ollama pull {tag}`")
            resp.raise_for_status()
            capabilities[tag] = resp.json().get("capabilities", [])
        if think is True and "thinking" not in capabilities[tag]:
            raise ValueError(f"{label}: think is on but '{tag}' does not support thinking (capabilities: {', '.join(capabilities[tag])})")


class LaboratoryWorkflow:
    def __init__(self, research_topic, openai_api_key, max_steps=100, num_papers_lit_review=5, agent_model_backbone=f"{DEFAULT_LLM_BACKBONE}", notes=list(), human_in_loop_flag=None, compile_pdf=True, mlesolver_max_steps=3, papersolver_max_steps=5, paper_index=0, except_if_fail=False, parallelized=False, lab_dir=None, lab_index=0, agentRxiv=False, agentrxiv_papers=5, phase_think=None, reward_model=None, review_model=None, lit_review_sources="multi", local_library=None, relevance_gate=False):
        """
        Initialize laboratory workflow
        @param research_topic: (str) description of research idea to explore
        @param max_steps: (int) max number of steps for each phase, i.e. compute tolerance budget
        @param num_papers_lit_review: (int) number of papers to include in the lit review
        @param agent_model_backbone: (str or dict) model backbone to use for agents
        @param phase_think: (dict) subtask -> thinking setting (True/False/None) for ollama models
        @param reward_model: (tuple) optional (model, think) for mle-solver/paper-solver scoring; default: the solver's own model
        @param review_model: (tuple) optional (model, think) for the reviewers; default: the report-refinement model
        @param notes: (list) notes for agent to follow during tasks
        @param lit_review_sources: (str) "multi" (Semantic Scholar, arXiv, open-access PDFs, local library) or "arxiv"
        @param local_library: (str) optional folder of PDFs for FULL_TEXT
        @param relevance_gate: (bool) ADD_PAPER needs a RELEVANCE line and the lit-review model's approval (default off)
        """
        self.agentRxiv = agentRxiv
        self.lit_review_sources = lit_review_sources
        self.local_library = local_library
        self.relevance_gate = relevance_gate
        self.max_prev_papers = 10
        self.parallelized = parallelized
        self.notes = notes
        self.lab_dir = lab_dir
        self.lab_index = lab_index
        self.max_steps = max_steps
        self.compile_pdf = compile_pdf
        self.paper_index = paper_index
        self.openai_api_key = openai_api_key
        self.except_if_fail = except_if_fail
        self.research_topic = research_topic
        self.model_backbone = agent_model_backbone
        self.num_papers_lit_review = num_papers_lit_review

        self.print_cost = True
        self.review_override = True # should review be overridden?
        self.review_ovrd_steps = 0 # review steps so far
        self.arxiv_paper_exp_time = 3
        self.reference_papers = list()

        ##########################################
        ####### COMPUTE BUDGET PARAMETERS ########
        ##########################################
        self.num_ref_papers = 1
        self.review_total_steps = 0 # num steps to take if overridden
        self.arxiv_num_summaries = 5
        self.num_agentrxiv_papers = agentrxiv_papers
        self.mlesolver_max_steps = mlesolver_max_steps
        self.papersolver_max_steps = papersolver_max_steps

        self.phases = PHASES
        self.phase_status = dict()
        for phase, subtasks in self.phases:
            for subtask in subtasks:
                self.phase_status[subtask] = False

        self.phase_models = dict()
        if type(agent_model_backbone) == str:
            for phase, subtasks in self.phases:
                for subtask in subtasks:
                    self.phase_models[subtask] = agent_model_backbone
        elif type(agent_model_backbone) == dict:
            self.phase_models = agent_model_backbone
        self.phase_think = phase_think or dict()
        self.reward_model = reward_model
        self.review_model = review_model

        self.human_in_loop_flag = human_in_loop_flag

        self.statistics_per_phase = {_subtask: {"time": 0.0, "steps": 0.0} for _subtask in SUBTASKS}

        self.save = True
        self.verbose = True
        self.reviewers = ReviewersAgent(model=self.model_backbone, notes=self.notes, openai_api_key=self.openai_api_key)
        self.phd = PhDStudentAgent(model=self.model_backbone, notes=self.notes, max_steps=self.max_steps, openai_api_key=self.openai_api_key)
        self.phd.lit_review_sources = lit_review_sources
        self.phd.relevance_gate = relevance_gate
        self.postdoc = PostdocAgent(model=self.model_backbone, notes=self.notes, max_steps=self.max_steps, openai_api_key=self.openai_api_key)
        self.professor = ProfessorAgent(model=self.model_backbone, notes=self.notes, max_steps=self.max_steps, openai_api_key=self.openai_api_key)
        self.ml_engineer = MLEngineerAgent(model=self.model_backbone, notes=self.notes, max_steps=self.max_steps, openai_api_key=self.openai_api_key)
        self.sw_engineer = SWEngineerAgent(model=self.model_backbone, notes=self.notes, max_steps=self.max_steps, openai_api_key=self.openai_api_key)


    def set_model(self, model, think=None):
        self.set_agent_attr("model", model)
        review_model = getattr(self, "review_model", None)
        self.reviewers.model, self.reviewers.think = review_model if review_model else (model, None)
        # thinking applies to every ollama call made from this lab's thread until the next subtask
        set_thread_think(think)

    def timed_input(self, prompt):
        """input() that adds the time spent waiting for the human to self.human_wait_total."""
        t = time.time()
        try: return input(prompt)
        finally: self.human_wait_total = getattr(self, "human_wait_total", 0.0) + time.time() - t

    def log_subtask_time(self, subtask, start_time, wait_start=0.0):
        """Print and record a subtask's wall time and copilot wait, and append them to {lab_dir}/phase_log.jsonl."""
        duration = time.time() - start_time
        human_wait = getattr(self, "human_wait_total", 0.0) - wait_start
        print(f"Subtask '{subtask}' completed in {duration:.2f} seconds ({human_wait:.2f} s waiting for human input).")
        self.statistics_per_phase[subtask]["time"] = duration
        if self.lab_dir is None: return
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "subtask": subtask, "model": self.phase_models.get(subtask),
                  "think": getattr(self, "phase_think", dict()).get(subtask), "seconds": round(duration, 1),
                  "human_wait_seconds": round(human_wait, 1)}
        with open(os.path.join(self.lab_dir, "phase_log.jsonl"), "a") as f: f.write(json.dumps(record) + "\n")

    def reward_kwargs(self):
        """Scoring model override for the solvers; empty means each solver scores with its own model."""
        reward_model = getattr(self, "reward_model", None)
        return {"reward_llm": reward_model[0], "reward_think": reward_model[1]} if reward_model else dict()

    def save_state(self, phase):
        """
        Save state for phase
        @param phase: (str) phase string
        @return: None
        """
        if self.lab_dir is not None: path = os.path.join(self.lab_dir, "state.pkl")
        else:
            os.makedirs("state_saves", exist_ok=True)
            path = f"state_saves/Paper{self.paper_index}.pkl"
        # written to a temporary file first, so a failed or interrupted save keeps the previous state
        with open(path + ".tmp", "wb") as f:
            pickle.dump(self, f)
        os.replace(path + ".tmp", path)
        # experiment figures live in the working directory; keep copies with the state so a resume can restore them
        if self.lab_dir is not None:
            for _fig in os.listdir("."):
                if _fig.startswith("Figure_") and _fig.endswith(".png"): shutil.copy(_fig, self.lab_dir)

    def set_agent_attr(self, attr, obj):
        """
        Set attribute for all agents
        @param attr: (str) agent attribute
        @param obj: (object) object attribute
        @return: None
        """
        setattr(self.phd, attr, obj)
        setattr(self.postdoc, attr, obj)
        setattr(self.professor, attr, obj)
        setattr(self.ml_engineer, attr, obj)
        setattr(self.sw_engineer, attr, obj)

    def reset_agents(self):
        """
        Reset all agent states
        @return: None
        """
        self.phd.reset()
        self.postdoc.reset()
        self.professor.reset()
        self.ml_engineer.reset()
        self.sw_engineer.reset()

    def check_before_subtask(self, subtask):
        """
        Stop (HaltRun, after saving the state) before a subtask that must not run: plan formulation after a literature
        review that added fewer than half of num_papers_lit_review papers, unless --allow-short-review (exit 4); any
        subtask with a placeholder task note (exit 5), before its model is set or any agent sees the note.
        """
        if subtask == "plan formulation" and not getattr(self, "allow_short_review", False):
            added, wanted = len(self.phd.lit_review), self.num_papers_lit_review
            if 2 * added < wanted:
                if self.save: self.save_state("literature review")
                raise HaltRun(EXIT_SHORT_REVIEW,
                    f"WARNING SHORT_REVIEW: the literature review added {added} of {wanted} papers (fewer than half); "
                    f"state saved in {self.lab_dir}. Stopped before plan formulation (exit {EXIT_SHORT_REVIEW}). To continue "
                    f"anyway: --load-existing-path {self.lab_dir} --allow-short-review")
        placeholders = [_n["note"] for _n in self.notes if subtask in _n["phases"] and is_placeholder(_n)]
        if placeholders:
            if self.save: self.save_state(subtask)
            raise HaltRun(EXIT_PLACEHOLDER_NOTES,
                f"PLACEHOLDER_NOTES: '{subtask}' has placeholder task notes ({placeholders[0][:100]}); state saved in "
                f"{self.lab_dir}. Stopped before it (exit {EXIT_PLACEHOLDER_NOTES}). Write its task-notes in the YAML, then "
                f"resume with --load-existing-path {self.lab_dir} (the YAML's notes replace the placeholder).")

    def perform_research(self):
        """
        Loop through all research phases
        @return: None
        """
        for phase, subtasks in self.phases:
            if self.verbose: print(f"{'*'*50}\nBeginning phase: {phase}\n{'*'*50}")
            for subtask in subtasks:
                # finished before a resume (or in the first round): not rerun, saved or logged again
                if self.phase_status.get(subtask):
                    if self.verbose: print(f"Skipping subtask: {subtask} (already done)")
                    continue
                self.check_before_subtask(subtask)
                subtask_start_time = time.time()
                # copilot wait is a running total, so a subtask that recurses (report refinement) counts nested waits too
                wait_start = getattr(self, "human_wait_total", 0.0)
                # label model calls (and forked experiment code) with the subtask for calls.jsonl / malformed log
                set_thread_phase(subtask)
                os.environ["AGENTLAB_PHASE"] = subtask
                if self.agentRxiv:
                    if self.verbose: print(f"{'&' * 30}\n[Lab #{self.lab_index} Paper #{self.paper_index}] Beginning subtask: {subtask}\n{'&' * 30}")
                else:
                    if self.verbose: print(f"{'&'*30}\nBeginning subtask: {subtask}\n{'&'*30}")
                if type(self.phase_models) == dict:
                    if subtask in self.phase_models:
                        self.set_model(self.phase_models[subtask], getattr(self, "phase_think", dict()).get(subtask))
                    else: raise ValueError(f"No model configured for subtask {subtask}")
                if (subtask not in self.phase_status or not self.phase_status[subtask]) and subtask == "literature review":
                    repeat = True
                    while repeat: repeat = self.literature_review()
                    self.phase_status[subtask] = True
                if (subtask not in self.phase_status or not self.phase_status[subtask]) and subtask == "plan formulation":
                    repeat = True
                    while repeat: repeat = self.plan_formulation()
                    self.phase_status[subtask] = True
                if (subtask not in self.phase_status or not self.phase_status[subtask]) and subtask == "data preparation":
                    repeat = True
                    while repeat: repeat = self.data_preparation()
                    self.phase_status[subtask] = True
                if (subtask not in self.phase_status or not self.phase_status[subtask]) and subtask == "running experiments":
                    repeat = True
                    while repeat: repeat = self.running_experiments()
                    self.phase_status[subtask] = True
                if (subtask not in self.phase_status or not self.phase_status[subtask]) and subtask == "results interpretation":
                    repeat = True
                    while repeat: repeat = self.results_interpretation()
                    self.phase_status[subtask] = True
                if (subtask not in self.phase_status or not self.phase_status[subtask]) and subtask == "report writing":
                    repeat = True
                    while repeat: repeat = self.report_writing()
                    self.phase_status[subtask] = True
                if (subtask not in self.phase_status or not self.phase_status[subtask]) and subtask == "report refinement":
                    return_to_exp_phase = self.report_refinement()

                    if not return_to_exp_phase:
                        if self.save: self.save_state(subtask)
                        self.log_subtask_time(subtask, subtask_start_time, wait_start)
                        if subtask == getattr(self, "stop_after", None): raise StopAfterSubtask(subtask)
                        return

                    self.set_agent_attr("second_round", return_to_exp_phase)
                    self.set_agent_attr("prev_report", copy(self.phd.report))
                    self.set_agent_attr("prev_exp_results", copy(self.phd.exp_results))
                    self.set_agent_attr("prev_results_code", copy(self.phd.results_code))
                    self.set_agent_attr("prev_interpretation", copy(self.phd.interpretation))

                    self.phase_status["plan formulation"] = False
                    self.phase_status["data preparation"] = False
                    self.phase_status["running experiments"] = False
                    self.phase_status["results interpretation"] = False
                    self.phase_status["report writing"] = False
                    self.phase_status["report refinement"] = False
                    self.perform_research()
                if self.save: self.save_state(subtask)
                self.log_subtask_time(subtask, subtask_start_time, wait_start)
                # raised (not returned) because report refinement recurses into perform_research
                if subtask == getattr(self, "stop_after", None): raise StopAfterSubtask(subtask)

    def report_refinement(self):
        """
        Perform report refinement phase
        @return: (bool) whether to repeat the phase
        """
        reviews = self.reviewers.inference(self.phd.plan, self.phd.report)
        print("Reviews:", reviews)
        if self.lab_dir is not None:
            with open(os.path.join(self.lab_dir, "refinement_reviews.jsonl"), "a") as f:
                f.write(json.dumps(review_record(self, self.reviewers)) + "\n")
        if self.human_in_loop_flag["report refinement"]:
            print(f"Provided are reviews from a set of three reviewers: {reviews}")
            self.timed_input("Would you like to be completed with the project or should the agents go back and improve their experimental results?\n (y) for go back (n) for complete project: ")
        else:
            review_prompt = f"Provided are reviews from a set of three reviewers: {reviews}. Would you like to be completed with the project or do you want to go back to the planning phase and improve your experiments?\n Type y and nothing else to go back, type n and nothing else for complete project."
            self.phd.phases.append("report refinement")
            if self.review_override:
                if self.review_total_steps == self.review_ovrd_steps:
                    response = "n"
                else:
                    response = "y"
                    self.review_ovrd_steps += 1
            else:
                response = self.phd.inference(
                    research_topic=self.research_topic, phase="report refinement", feedback=review_prompt, step=0)
            if len(response) == 0:
                raise Exception("Model did not respond")
            response = response.lower().strip()[0]
            if response == "n":
                if self.verbose: print("*"*40, "\n", "REVIEW COMPLETE", "\n", "*"*40)
                return False
            elif response == "y":
                self.set_agent_attr("reviewer_response", f"Provided are reviews from a set of three reviewers: {reviews}.")
                return True
            else: raise Exception("Model did not respond")

    def report_writing(self):
        """
        Perform report writing phase
        @return: (bool) whether to repeat the phase
        """
        # experiment notes
        report_notes = [_note["note"] for _note in self.ml_engineer.notes if "report writing" in _note["phases"]]
        report_notes = f"Notes for the task objective: {report_notes}\n" if len(report_notes) > 0 else ""
        # instantiate mle-solver
        from papersolver import PaperSolver
        self.reference_papers = []
        solver = PaperSolver(notes=report_notes, max_steps=self.papersolver_max_steps, plan=self.phd.plan, exp_code=self.phd.results_code, exp_results=self.phd.exp_results, insights=self.phd.interpretation, lit_review=self.phd.lit_review, ref_papers=self.reference_papers, topic=research_topic, openai_api_key=self.openai_api_key, llm_str=self.model_backbone["report writing"], compile_pdf=compile_pdf, save_loc=self.lab_dir, paper_sources=getattr(self, "lit_review_sources", "multi"), **self.reward_kwargs())
        # run initialization for solver
        solver.initial_solve()
        # run solver for N mle optimization steps
        for _ in range(self.papersolver_max_steps): solver.solve()
        # get best report results
        report = "\n".join(solver.best_report[0][0])
        score = solver.best_report[0][1]
        match = re.search(r'\\title\{([^}]*)\}', report)
        if match: report_title = match.group(1).replace(" ", "_")
        else: report_title = "\n".join([str(random.randint(0, 10)) for _ in range(10)])
        if self.agentRxiv: shutil.copyfile(self.lab_dir + "/tex/temp.pdf", f"uploads/{report_title}.pdf")
        if self.verbose: print(f"Report writing completed, reward function score: {score}")
        if self.human_in_loop_flag["report writing"]:
            retry = self.human_in_loop("report writing", report)
            if retry: return retry
        self.set_agent_attr("report", report)
        readme = self.professor.generate_readme()
        save_to_file(f"./{self.lab_dir}", "readme.md", readme)
        save_to_file(f"./{self.lab_dir}", "report.txt", report)
        self.reset_agents()
        return False

    def results_interpretation(self):
        """
        Perform results interpretation phase
        @return: (bool) whether to repeat the phase
        """
        max_tries = self.max_steps
        dialogue = str()
        # iterate until max num tries to complete task is exhausted
        for _i in range(max_tries):
            print(f"@@ Lab #{self.lab_index} Paper #{self.paper_index} @@")
            resp = self.postdoc.inference(self.research_topic, "results interpretation", feedback=dialogue, step=_i)
            if self.verbose: print("Postdoc: ", resp, "\n~~~~~~~~~~~")
            dialogue = str()
            if "```DIALOGUE" in resp:
                dialogue = extract_prompt(resp, "DIALOGUE")
                dialogue = f"The following is dialogue produced by the postdoctoral researcher: {dialogue}"
                if self.verbose: print("#"*40, "\n", "Postdoc Dialogue:", dialogue, "\n", "#"*40)
            if "```INTERPRETATION" in resp:
                interpretation = extract_prompt(resp, "INTERPRETATION")
                if self.human_in_loop_flag["results interpretation"]:
                    retry = self.human_in_loop("results interpretation", interpretation)
                    if retry: return retry
                self.set_agent_attr("interpretation", interpretation)
                # reset agent state
                self.reset_agents()
                self.statistics_per_phase["results interpretation"]["steps"] = _i
                return False
            resp = self.phd.inference(self.research_topic, "results interpretation", feedback=dialogue, step=_i)
            if self.verbose: print("PhD Student: ", resp, "\n~~~~~~~~~~~")
            dialogue = str()
            if "```DIALOGUE" in resp:
                dialogue = extract_prompt(resp, "DIALOGUE")
                dialogue = f"The following is dialogue produced by the PhD student: {dialogue}"
                if self.verbose: print("#"*40, "\n", "PhD Dialogue:", dialogue, "#"*40, "\n")
        raise Exception("Max tries during phase: Results Interpretation")

    def running_experiments(self):
        """
        Perform running experiments phase
        @return: (bool) whether to repeat the phase
        """
        # experiment notes
        experiment_notes = [_note["note"] for _note in self.ml_engineer.notes if "running experiments" in _note["phases"]]
        experiment_notes = f"Notes for the task objective: {experiment_notes}\n" if len(experiment_notes) > 0 else ""
        # instantiate mle-solver
        solver = MLESolver(dataset_code=self.ml_engineer.dataset_code, notes=experiment_notes, insights=self.ml_engineer.lit_review_sum, max_steps=self.mlesolver_max_steps, plan=self.ml_engineer.plan, openai_api_key=self.openai_api_key, llm_str=self.model_backbone["running experiments"], **self.reward_kwargs())
        # run initialization for solver
        solver.initial_solve()
        # run solver for N mle optimization steps
        for _ in range(self.mlesolver_max_steps-1):
            solver.solve()
        # get best code results
        code = "\n".join(solver.best_codes[0][0])
        # regenerate figures from top code
        #execute_code(code)
        score = solver.best_codes[0][1]
        exp_results = solver.best_codes[0][2]
        if self.verbose: print(f"Running experiments completed, reward function score: {score}")
        if self.human_in_loop_flag["running experiments"]:
            retry = self.human_in_loop("running experiments", code)
            if retry: return retry
        save_to_file(f"./{self.lab_dir}/src", "run_experiments.py", code)
        save_to_file(f"./{self.lab_dir}/src", "experiment_output.log", exp_results)
        self.set_agent_attr("results_code", code)
        self.set_agent_attr("exp_results", exp_results)
        # reset agent state
        self.reset_agents()
        return False

    def data_preparation(self):
        """
        Perform data preparation phase
        @return: (bool) whether to repeat the phase
        """
        max_tries = self.max_steps
        ml_feedback = str()
        ml_dialogue = str()
        swe_feedback = str()
        ml_command = str()
        hf_engine = HFDataSearch()
        # iterate until max num tries to complete task is exhausted
        for _i in range(max_tries):
            print(f"@@ Lab #{self.lab_index} Paper #{self.paper_index} @@")
            if ml_feedback != "":
                ml_feedback_in = "Feedback provided to the ML agent: " + ml_feedback
            else: ml_feedback_in = ""
            resp = self.sw_engineer.inference(self.research_topic, "data preparation", feedback=f"{ml_dialogue}\nFeedback from previous command: {swe_feedback}\n{ml_command}{ml_feedback_in}", step=_i)
            swe_feedback = str()
            swe_dialogue = str()
            if "```DIALOGUE" in resp:
                dialogue = extract_prompt(resp, "DIALOGUE")
                swe_dialogue = f"\nThe following is dialogue produced by the SW Engineer: {dialogue}\n"
                if self.verbose: print("#"*40, f"\nThe following is dialogue produced by the SW Engineer: {dialogue}", "\n", "#"*40)
            if "```SUBMIT_CODE" in resp:
                final_code = extract_prompt(resp, "SUBMIT_CODE")
                code_resp = execute_code(final_code, timeout=60)
                if self.verbose: print("!"*100, "\n", f"CODE RESPONSE: {code_resp}")
                swe_feedback += f"\nCode Response: {code_resp}\n"
                if "[CODE EXECUTION ERROR]" in code_resp:
                    swe_feedback += "\nERROR: Final code had an error and could not be submitted! You must address and fix this error.\n"
                else:
                    if self.human_in_loop_flag["data preparation"]:
                        retry = self.human_in_loop("data preparation", final_code)
                        if retry: return retry
                    save_to_file(f"./{self.lab_dir}/src", "load_data.py", final_code)
                    self.set_agent_attr("dataset_code", final_code)
                    # reset agent state
                    self.reset_agents()
                    self.statistics_per_phase["data preparation"]["steps"] = _i
                    return False

            if ml_feedback != "":
                ml_feedback_in = "Feedback from previous command: " + ml_feedback
            else:
                ml_feedback_in = ""
            resp = self.ml_engineer.inference(
                self.research_topic, "data preparation",
                feedback=f"{swe_dialogue}\n{ml_feedback_in}", step=_i)
            #if self.verbose: print("ML Engineer: ", resp, "\n~~~~~~~~~~~")
            ml_feedback = str()
            ml_dialogue = str()
            ml_command = str()
            if "```DIALOGUE" in resp:
                dialogue = extract_prompt(resp, "DIALOGUE")
                ml_dialogue = f"\nThe following is dialogue produced by the ML Engineer: {dialogue}\n"
                if self.verbose: print("#" * 40, f"\nThe following is dialogue produced by the ML Engineer: {dialogue}", "#" * 40, "\n")
            if "```python" in resp:
                code = extract_prompt(resp, "python")
                code = self.ml_engineer.dataset_code + "\n" + code
                code_resp = execute_code(code, timeout=120)
                ml_command = f"Code produced by the ML agent:\n{code}"
                ml_feedback += f"\nCode Response: {code_resp}\n"
                if self.verbose: print("!"*100, "\n", f"CODE RESPONSE: {code_resp}")
            if "```SEARCH_HF" in resp:
                hf_query = extract_prompt(resp, "SEARCH_HF")
                hf_res = "\n".join(hf_engine.results_str(hf_engine.retrieve_ds(hf_query)))
                ml_command = f"HF search command produced by the ML agent:\n{hf_query}"
                ml_feedback += f"Huggingface results: {hf_res}\n"
        raise Exception("Max tries during phase: Data Preparation")

    def plan_formulation(self):
        """
        Perform plan formulation phase
        @return: (bool) whether to repeat the phase
        """
        max_tries = self.max_steps
        dialogue = str()
        # iterate until max num tries to complete task is exhausted
        for _i in range(max_tries):
            print(f"@@ Lab #{self.lab_index} Paper #{self.paper_index} @@")
            # inference postdoc to
            resp = self.postdoc.inference(self.research_topic, "plan formulation", feedback=dialogue, step=_i)
            if self.verbose: print("Postdoc: ", resp, "\n~~~~~~~~~~~")
            dialogue = str()

            if "```DIALOGUE" in resp:
                dialogue = extract_prompt(resp, "DIALOGUE")
                dialogue = f"The following is dialogue produced by the postdoctoral researcher: {dialogue}"
                if self.verbose: print("#"*40, "\n", "Postdoc Dialogue:", dialogue, "\n", "#"*40)

            if "```PLAN" in resp:
                plan = extract_prompt(resp, "PLAN")
                if self.human_in_loop_flag["plan formulation"]:
                    retry = self.human_in_loop("plan formulation", plan)
                    if retry: return retry
                self.set_agent_attr("plan", plan)
                # reset agent state
                self.reset_agents()
                self.statistics_per_phase["plan formulation"]["steps"] = _i
                return False

            resp = self.phd.inference(self.research_topic, "plan formulation", feedback=dialogue, step=_i)
            if self.verbose: print("PhD Student: ", resp, "\n~~~~~~~~~~~")

            dialogue = str()
            if "```DIALOGUE" in resp:
                dialogue = extract_prompt(resp, "DIALOGUE")
                dialogue = f"The following is dialogue produced by the PhD student: {dialogue}"
                if self.verbose: print("#"*40, "\n", "PhD Dialogue:", dialogue, "#"*40, "\n")
        if self.except_if_fail:
            raise Exception("Max tries during phase: Plan Formulation")
        else:
            plan = "No plan specified."
            if self.human_in_loop_flag["plan formulation"]:
                retry = self.human_in_loop("plan formulation", plan)
                if retry: return retry
            self.set_agent_attr("plan", plan)
            # reset agent state
            self.reset_agents()
            return False

    # after this many rejections in one review the gate lets papers through, so the review cannot stall
    GATE_MAX_REJECTIONS = 8

    def relevance_check(self, review, engine):
        """
        Relevance gate before ADD_PAPER. The block must be: paper ID, a "RELEVANCE: ..." line, the summary. Duplicates
        are rejected; otherwise the lit-review model judges the paper (title and abstract, or the start of its text)
        against the research topic. A malformed verdict, a paper with no text to judge, or more than
        GATE_MAX_REJECTIONS rejections lets the paper through (logged).
        @return: (accepted, feedback if rejected, the block without the RELEVANCE line, log record)
        """
        from paper_sources import normalize_paper_id, paper_key
        lines = review.strip().split("\n")
        rel_index = next((_i for _i, _l in enumerate(lines[1:], 1) if re.match(r"^\s*relevance\s*:", _l, re.I)), None)
        if rel_index is None:
            return (False, "Paper was not added: the ADD_PAPER command needs a line 'RELEVANCE: <one line on how this paper "
                    "relates to the research topic>' right after the paper ID, then the summary.", review,
                    {"decision": "rejected", "reason": "missing relevance"})
        relevance = re.sub(r"^\s*relevance\s*:\s*", "", lines[rel_index], flags=re.I).strip()
        cleaned = "\n".join(lines[:rel_index] + lines[rel_index + 1:])
        record = {"relevance": relevance[:300]}
        ref = normalize_paper_id(lines[0])
        if ref is None: return True, None, cleaned, record  # add_review reports the bad ID
        known = {paper_key(_r) for _r in (normalize_paper_id(_p["arxiv_id"]) for _p in self.phd.lit_review) if _r}
        if paper_key(ref) in known:
            return (False, f"Paper {ref.id} is already in the literature review; add a different paper.", cleaned,
                    {**record, "decision": "rejected", "reason": "duplicate"})
        # what the judge reads: title + abstract (Semantic Scholar), else the start of the paper's text (cached, so
        # add_review does not fetch it again)
        title, about = None, None
        try:
            if hasattr(engine, "fetch_paper"):
                paper = engine.fetch_paper(lines[0])
                title = paper.get("title")
                about = f"Abstract: {paper['abstract']}" if paper.get("abstract") else paper["text"][:3000]
            else: about = engine.retrieve_full_paper_text(ref.id)[:3000]
        except Exception as e: record["note"] = f"no text to judge: {type(e).__name__}: {e}"[:300]
        record["title"] = title
        if not about:
            return True, None, cleaned, {**record, "reason": "accepted unjudged (no title/abstract)"}
        if self.gate_rejections >= self.GATE_MAX_REJECTIONS:
            return True, None, cleaned, {**record, "reason": f"gate exhausted ({self.gate_rejections} rejections)"}
        prompt = (f"Research topic:\n{self.research_topic}\n\nPaper: {title or ref.id}\n{about}\n\n"
                  f"The researcher says it is relevant because: {relevance}\n\n"
                  "Is this paper related to the research topic, i.e. could it inform the method, baselines, evaluation or "
                  "framing of this project? A paper about a different problem or domain is UNRELATED even if the "
                  "researcher argues otherwise.\nAnswer with RELATED or UNRELATED on the first line and a one-sentence "
                  "reason on the second line.")
        verdict_of = lambda _r: (_r.strip().split() or [""])[0].strip("*:.`").upper()
        answer = query_model_checked(
            model_str=self.phd.model, system_prompt="You decide whether a paper belongs in the literature review of a research project.",
            prompt=prompt, temp=0.0, openai_api_key=self.openai_api_key, where="lit_review/relevance_gate",
            is_valid=lambda _r: verdict_of(_r) in ("RELATED", "UNRELATED"), expected="RELATED or UNRELATED\n<one-sentence reason>")
        verdict = verdict_of(answer)
        reason = " ".join(answer.strip().split("\n")[1:]).strip()[:300] or answer.strip()[:300]
        record["judge"] = answer.strip()[:500]
        if verdict == "UNRELATED":
            self.gate_rejections += 1
            print(f"Relevance gate: rejected {ref.id}{f' ({title})' if title else ''}: {reason}", flush=True)
            return (False, f"Paper {ref.id} was not added: it was judged unrelated to the research topic: {reason} "
                    "Look for papers on the research topic itself.", cleaned, {**record, "decision": "rejected", "reason": "unrelated"})
        if verdict != "RELATED": record["reason"] = "accepted, judge reply malformed"
        return True, None, cleaned, record

    def literature_review(self):
        """
        Perform literature review phase
        @return: (bool) whether to repeat the phase
        """
        if getattr(self, "lit_review_sources", "multi") == "arxiv": arx_eng = ArxivSearch()
        else:
            from paper_sources import PaperSearch
            arx_eng = PaperSearch(local_library=getattr(self, "local_library", None))
        max_tries = self.max_steps # lit review often requires extra steps
        # get initial response from PhD agent
        resp = self.phd.inference(self.research_topic, "literature review", step=0, temp=0.4)
        if self.verbose: print(resp, "\n~~~~~~~~~~~")
        self.gate_rejections = 0
        # iterate until max num tries to complete task is exhausted
        for _i in range(max_tries):
            print(f"@@ Lab #{self.lab_index} Paper #{self.paper_index} @@")
            feedback = str()
            # grab summary of papers from arxiv
            if "```SUMMARY" in resp:
                query = extract_prompt(resp, "SUMMARY")
                papers = arx_eng.find_papers_by_str(query, N=self.arxiv_num_summaries)
                if self.agentRxiv:
                    if GLOBAL_AGENTRXIV.num_papers() > 0:
                        papers += GLOBAL_AGENTRXIV.search_agentrxiv(query, self.num_agentrxiv_papers,)
                where = "arXiv papers" if getattr(self, "lit_review_sources", "multi") == "arxiv" else "papers"
                feedback = f"You requested {where} related to the query {query}, here was the response\n{papers}"
                log_lit_review({"event": "summary", "query": query.strip()[:200], "results": (papers or "").count("Title: "),
                                "source": getattr(arx_eng, "last_search_source", None) or "arxiv"})

            # grab full text from arxiv ID
            elif "```FULL_TEXT" in resp:
                query = extract_prompt(resp, "FULL_TEXT")
                if self.agentRxiv and "AgentRxiv" in query: full_text = GLOBAL_AGENTRXIV.retrieve_full_text(query,)
                else:
                    full_text = arx_eng.retrieve_full_paper_text(query)
                    m = re.match(r"\[Full text source: ([^(\]]+)", full_text or "")
                    log_lit_review({"event": "full_text", "id": query.strip()[:120], "chars": len(full_text or ""),
                                    "source": m.group(1).strip() if m else ("failed" if (full_text or "").startswith("FULL_TEXT unavailable") else "arXiv")})
                # expiration timer so that paper does not remain in context too long
                arxiv_paper = f"```EXPIRATION {self.arxiv_paper_exp_time}\n" + full_text + "```"
                feedback = arxiv_paper

            # if add paper, extract and add to lit review, provide feedback
            elif "```ADD_PAPER" in resp:
                query = extract_prompt(resp, "ADD_PAPER")
                if self.agentRxiv and "AgentRxiv" in query: feedback, text = self.phd.add_review(query, arx_eng, agentrxiv=True, GLOBAL_AGENTRXIV=GLOBAL_AGENTRXIV)
                else:
                    accepted, feedback, review, record = self.relevance_check(query, arx_eng) if getattr(self, "relevance_gate", False) else (True, None, query, {})
                    text = ""
                    if accepted:
                        feedback, text = self.phd.add_review(review, arx_eng)
                        record["decision"] = "added" if text else "failed"
                        if not text: record["reason"] = feedback[:300]
                        else: record.setdefault("source", self.phd.lit_review[-1].get("source"))
                    log_lit_review({"event": "add_paper", "id": query.strip().split("\n")[0][:120], **record})
                if text and len(self.reference_papers) < self.num_ref_papers:
                    self.reference_papers.append(text)

            # completion condition
            if len(self.phd.lit_review) >= self.num_papers_lit_review:
                # generate formal review
                lit_review_sum = self.phd.format_review()
                # if human in loop -> check if human is happy with the produced review
                if self.human_in_loop_flag["literature review"]:
                    retry = self.human_in_loop("literature review", lit_review_sum)
                    # if not happy, repeat the process with human feedback
                    if retry:
                        self.phd.lit_review = []
                        return retry
                # otherwise, return lit review and move on to next stage
                if self.verbose: print(self.phd.lit_review_sum)
                # set agent
                self.set_agent_attr("lit_review_sum", lit_review_sum)
                # reset agent state
                self.reset_agents()
                self.statistics_per_phase["literature review"]["steps"] = _i
                return False
            resp = self.phd.inference(self.research_topic, "literature review", feedback=feedback, step=_i + 1, temp=0.4)
            if self.verbose: print(resp, "\n~~~~~~~~~~~")
        if self.except_if_fail: raise Exception("Max tries during phase: Literature Review")
        else:
            if len(self.phd.lit_review) >= self.num_papers_lit_review:
                # generate formal review
                lit_review_sum = self.phd.format_review()
                # if human in loop -> check if human is happy with the produced review
                if self.human_in_loop_flag["literature review"]:
                    retry = self.human_in_loop("literature review", lit_review_sum)
                    # if not happy, repeat the process with human feedback
                    if retry:
                        self.phd.lit_review = []
                        return retry
                # otherwise, return lit review and move on to next stage
                if self.verbose: print(self.phd.lit_review_sum)
                # set agent
                self.set_agent_attr("lit_review_sum", lit_review_sum)
                # reset agent state
                self.reset_agents()
                self.statistics_per_phase["literature review"]["steps"] = _i
                return False
            # out of steps with too few papers: keep what was added, so plan formulation does not get an empty review
            # (with fewer than half, check_before_subtask stops the run unless --allow-short-review)
            added = len(self.phd.lit_review)
            print(f"WARNING: the literature review ran out of steps ({max_tries}) with {added} of "
                  f"{self.num_papers_lit_review} papers")
            if added > 0:
                self.set_agent_attr("lit_review_sum", self.phd.format_review())
                self.reset_agents()
            self.statistics_per_phase["literature review"]["steps"] = max_tries
            return False

    def human_in_loop(self, phase, phase_prod):
        """
        Get human feedback for phase output
        @param phase: (str) current phase
        @param phase_prod: (str) current phase result
        @return: (bool) whether to repeat the loop
        """
        print("\n\n\n\n\n")
        print(f"Presented is the result of the phase [{phase}]: {phase_prod}")
        y_or_no = None
        # repeat until a valid answer is provided
        while y_or_no not in ["y", "n"]:
            y_or_no = self.timed_input("\n\n\nAre you happy with the presented content? Respond Y or N: ").strip().lower()
            # if person is happy with feedback, move on to next stage
            if y_or_no == "y": pass
            # if not ask for feedback and repeat
            elif y_or_no == "n":
                # ask the human for feedback
                notes_for_agent = self.timed_input("Please provide notes for the agent so that they can try again and improve performance: ")
                # reset agent state
                self.reset_agents()
                # add suggestions to the notes
                self.notes.append({
                    "phases": [phase],
                    "note": notes_for_agent})
                return True
            else: print("Invalid response, type Y or N")
        return False

class AgentRxiv:
    def __init__(self, lab_index=0, model_str=None):
        self.lab_index = lab_index
        self.model_str = model_str
        import app as agentrxiv_app  # Flask + SentenceTransformer, only needed for AgentRxiv
        self.agentrxiv_app = agentrxiv_app
        self.server_thread = None
        self.initialize_server()
        self.pdf_text = dict()
        self.summaries = dict()

    def initialize_server(self):
        # Calculate the port dynamically
        port = 5000 + self.lab_index
        # Start the server on the computed port using a lambda to pass the port value
        self.server_thread = threading.Thread(target=lambda: self.run_server(port))
        self.server_thread.daemon = True
        self.server_thread.start()
        time.sleep(5)  # allow time for the server to start up

    @staticmethod
    def num_papers():
        return len(os.listdir("uploads"))

    def retrieve_full_text(self, arxiv_id):
        try:
            return self.pdf_text[arxiv_id]
        except Exception:
            return "Paper ID not found?"

    @staticmethod
    def read_pdf_pypdf2(pdf_path):
        import PyPDF2
        with open(pdf_path, 'rb') as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)
            text = ''
            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                text += page.extract_text()
        return text

    def search_agentrxiv(self, search_query, num_papers):
        # Use the dynamic port here as well
        url = f'http://127.0.0.1:{5000 + self.lab_index}/api/search?q={search_query}'
        return_str = str()
        try:
            with self.agentrxiv_app.app.app_context():
                self.agentrxiv_app.update_papers_from_uploads()
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            return_str += "Search Query:" + data['query']
            return_str += "Results:"
            for result in data['results'][:num_papers]:
                arxiv_id = f"AgentRxiv:ID_{result['id']}"
                if arxiv_id not in self.summaries:
                    filename = Path(f'_tmp_{self.lab_index}.pdf')
                    response = requests.get(result['pdf_url'])
                    filename.write_bytes(response.content)
                    self.pdf_text[arxiv_id] = self.read_pdf_pypdf2(f'_tmp_{self.lab_index}.pdf')
                    pdf_tokens = encoding.encode(self.pdf_text[arxiv_id], disallowed_special=())
                    self.summaries[arxiv_id] = query_model(
                        prompt=encoding.decode(pdf_tokens[:AGENTRXIV_SUMMARY_MAX_TOKENS]),
                        system_prompt="Please provide a 5 sentence summary of this paper.",
                        model_str=self.model_str
                    )
                return_str += f"Title: {result['filename']}"
                return_str += f"Summary: {self.summaries[arxiv_id]}\n"
                formatted_date = date.today().strftime("%d/%m/%Y")
                return_str += f"Publication Date: {formatted_date}\n"
                return_str += f"arXiv paper ID: AgentRxiv:ID_{result['id']}"
                return_str += "-" * 40
        except Exception as e:
            print(f"AgentRxiv Error: {e}")
            return_str += f"Error: {e}"
        return return_str

    def run_server(self, port):
        self.agentrxiv_app.run_app(port=port)


def parse_arguments():
    parser = argparse.ArgumentParser(description="AgentLaboratory Research Workflow")

    parser.add_argument(
        '--yaml-location',
        type=str,
        default="experiment_configs/MATH_ollama_minimal.yaml",
        help='Location of YAML to load config data.'
    )
    parser.add_argument(
        '--load-existing-path',
        type=str,
        default=None,
        help='Resume from a saved lab state (a state.pkl or its lab folder); overrides load-existing in the YAML.'
    )
    parser.add_argument(
        '--stop-after',
        type=str,
        default=None,
        help='Save the state and exit cleanly after this subtask (e.g. "results interpretation").'
    )
    parser.add_argument(
        '--fork-from',
        type=str,
        default=None,
        help='Resume a copy of a saved lab (a lab folder or its state.pkl) in a new run folder; the source is never written.'
    )
    parser.add_argument(
        '--variant',
        type=str,
        default=None,
        help='Name of the fork (letters, digits, - _ .); the run folder is <timestamp>_<config>_<variant>.'
    )
    parser.add_argument(
        '--allow-short-review',
        action='store_true',
        help='Go on to plan formulation even if the literature review added fewer than half of num-papers-lit-review '
             'papers (otherwise the run saves its state and exits with code 4).'
    )

    return parser.parse_args()


def parse_yaml(yaml_file_loc):
    with open(yaml_file_loc, 'r') as file: agentlab_data = yaml.safe_load(file)
    class YamlDataHolder:
        def __init__(self): pass
    parser = YamlDataHolder()
    if "copilot-mode" in agentlab_data: parser.copilot_mode = agentlab_data["copilot-mode"]
    elif "copilot_mode" in agentlab_data: parser.copilot_mode = agentlab_data["copilot_mode"]
    else: parser.copilot_mode = False
    # resume from a saved lab state; load-previous is the old name of load-existing
    parser.load_existing = agentlab_data.get("load-existing", agentlab_data.get("load-previous", False))
    parser.load_existing_path = agentlab_data.get("load-existing-path")
    if 'research-topic' in agentlab_data: parser.research_topic = agentlab_data["research-topic"]
    # upstream cloud keys: only ollama: models run here, so a key in the YAML is ignored
    for _key in ("api-key", "deepseek-api-key"):
        if _key in agentlab_data: print(f"WARNING: {_key} in {yaml_file_loc} is ignored (only ollama: models are supported)")
    if 'compile-latex' in agentlab_data: parser.compile_latex = agentlab_data["compile-latex"]
    else: parser.compile_latex = True
    if 'llm-backend' in agentlab_data: parser.llm_backend = agentlab_data["llm-backend"]
    else: parser.llm_backend = DEFAULT_LLM_BACKBONE
    # defaults to the literature-review phase model (resolved in main)
    parser.lit_review_backend = agentlab_data.get("lit-review-backend")
    parser.lit_review_sources = agentlab_data.get("lit-review-sources", "multi")
    if parser.lit_review_sources not in ("multi", "arxiv"):
        raise ValueError(f"lit-review-sources must be multi or arxiv, not {parser.lit_review_sources!r}")
    parser.local_library = agentlab_data.get("local-library")
    parser.relevance_gate = agentlab_data.get("lit-review-relevance-gate", False)
    if parser.local_library and not os.path.isdir(os.path.expanduser(parser.local_library)):
        raise ValueError(f"local-library folder not found: {parser.local_library}")
    parser.phase_backends = agentlab_data.get("phase-backends")
    parser.think = agentlab_data.get("think")
    # optional scoring overrides; default to the model of the loop they score in
    parser.reward_model = agentlab_data.get("reward-model")
    parser.review_model = agentlab_data.get("review-model")
    if 'language' in agentlab_data: parser.language = agentlab_data["language"]
    else: parser.language = "English"
    if 'num-papers-lit-review' in agentlab_data: parser.num_papers_lit_review = agentlab_data["num-papers-lit-review"]
    else: parser.num_papers_lit_review = 5
    if 'mlesolver-max-steps' in agentlab_data: parser.mlesolver_max_steps = agentlab_data["mlesolver-max-steps"]
    else: parser.mlesolver_max_steps = 3
    if 'papersolver-max-steps' in agentlab_data: parser.papersolver_max_steps = agentlab_data["papersolver-max-steps"]
    else: parser.papersolver_max_steps = 5
    if 'task-notes' in agentlab_data: parser.task_notes = agentlab_data["task-notes"]
    else: parser.task_notes = []
    if 'num-papers-to-write' in agentlab_data: parser.num_papers_to_write = agentlab_data["num-papers-to-write"]
    else: parser.num_papers_to_write = 100
    if 'parallel-labs' in agentlab_data: parser.parallel_labs = agentlab_data["parallel-labs"]
    else: parser.parallel_labs = False
    if 'num-parallel-labs' in agentlab_data: parser.num_parallel_labs = agentlab_data["num-parallel-labs"]
    else: parser.num_parallel_labs = 8
    if 'except-if-fail' in agentlab_data: parser.except_if_fail = agentlab_data["except-if-fail"]
    else: parser.except_if_fail = False
    if 'agentRxiv' in agentlab_data: parser.agentRxiv = agentlab_data["agentRxiv"]
    else: parser.agentRxiv = False
    if 'construct-agentRxiv' in agentlab_data: parser.construct_agentRxiv = agentlab_data["construct-agentRxiv"]
    else: parser.construct_agentRxiv = False
    if 'agentrxiv-papers' in agentlab_data: parser.agentrxiv_papers = agentlab_data["agentrxiv-papers"]
    else:  parser.agentrxiv_papers = 5

    if 'lab-index' in agentlab_data: parser.lab_index = agentlab_data["lab-index"]
    else: parser.lab_index = 0
    return parser


if __name__ == "__main__":
    user_args = parse_arguments()
    yaml_to_use = user_args.yaml_location
    args = parse_yaml(yaml_to_use)
    stop_after = check_subtask_name(user_args.stop_after, "--stop-after") if user_args.stop_after else None

    llm_backend = args.llm_backend
    # per-subtask models and thinking; unknown phase names, missing models and unsupported thinking fail here, before any prompt
    agent_models, phase_think = resolve_phase_config(llm_backend, args.phase_backends, args.think)
    lit_review_backend = args.lit_review_backend or agent_models["literature review"]
    reward_model = resolve_override(args.reward_model, "reward-model")
    review_model = resolve_override(args.review_model, "review-model")
    # only ollama:<tag> runs (anthropic: is reserved until its budget guard exists); fail before any folder or prompt
    for _label, _model in ([(f"phase-backends.{_s}", agent_models[_s]) for _s in SUBTASKS] + [("lit-review-backend", lit_review_backend)]
                           + [(_key, _o[0]) for _key, _o in (("reward-model", reward_model), ("review-model", review_model)) if _o]):
        check_model_backend(_model, _label)
    validate_ollama_models(
        [(f"phase-backends.{_s}", agent_models[_s], phase_think[_s]) for _s in SUBTASKS]
        + [("lit-review-backend", lit_review_backend, phase_think["literature review"])]
        + [(_key, _o[0], parse_think(_o[1])) for _key, _o in (("reward-model", reward_model), ("review-model", review_model)) if _o])
    load_existing_path = user_args.load_existing_path or args.load_existing_path
    load_existing = bool(user_args.load_existing_path) or (
        args.load_existing.lower() == "true" if type(args.load_existing) == str else bool(args.load_existing))
    resume_lab = resume_state = None
    fork_from = user_args.fork_from
    if fork_from:
        if load_existing: raise ValueError("--fork-from cannot be combined with load-existing / --load-existing-path")
        if not user_args.variant or not re.fullmatch(r"[A-Za-z0-9_.-]+", user_args.variant):
            raise ValueError("--fork-from needs --variant <name> (letters, digits, - _ .)")
        source_lab = fork_source(fork_from)
        source_run = os.path.dirname(source_lab)
        if os.path.abspath(source_run) == os.path.abspath(RUNS_DIR): raise ValueError(f"--fork-from: {source_lab} is not inside a run folder")
        # every file of the source run, checked again when the fork ends
        source_manifest = tree_manifest(source_run)
        # read only, for the topic and the experiment model; the fork runs on its own copy
        resume_lab, resume_state = load_lab_state(source_lab)
        configure_experiment_model(resume_lab.phase_models, getattr(resume_lab, "phase_think", phase_think))
    elif user_args.variant: raise ValueError("--variant is only used with --fork-from")
    if load_existing:
        if not load_existing_path: raise ValueError("load-existing needs load-existing-path (a state.pkl or its lab folder)")
        resume_lab, resume_state = load_lab_state(load_existing_path)
        # the saved lab keeps its own models; the YAML's only matter for a new run
        for _s in SUBTASKS:
            if resume_lab.phase_models.get(_s) != agent_models[_s]:
                print(f"WARNING resume: {_s} uses the saved model {resume_lab.phase_models.get(_s)}, not {agent_models[_s]} from the YAML")
        configure_experiment_model(resume_lab.phase_models, getattr(resume_lab, "phase_think", phase_think))
    else: configure_experiment_model(agent_models, phase_think)
    human_mode =  args.copilot_mode.lower() == "true" if type(args.copilot_mode) == str else args.copilot_mode
    compile_pdf = args.compile_latex.lower() == "true" if type(args.compile_latex) == str else args.compile_latex
    parallel_labs = args.parallel_labs.lower() == "true" if type(args.parallel_labs) == str else args.parallel_labs
    except_if_fail = args.except_if_fail.lower() == "true" if type(args.except_if_fail) == str else args.except_if_fail
    agentRxiv = args.agentRxiv.lower() == "true" if type(args.agentRxiv) == str else args.agentRxiv
    construct_agentRxiv = args.construct_agentRxiv.lower() == "true" if type(args.construct_agentRxiv) == str else args.construct_agentRxiv
    lab_index = int(args.lab_index) if type(args.construct_agentRxiv) == str else args.lab_index

    try: num_papers_to_write = int(args.num_papers_to_write.lower()) if type(args.num_papers_to_write) == str else args.num_papers_to_write
    except Exception: raise Exception("args.num_papers_lit_review must be a valid integer!")
    try: num_papers_lit_review = int(args.num_papers_lit_review.lower()) if type(args.num_papers_lit_review) == str else args.num_papers_lit_review
    except Exception: raise Exception("args.num_papers_lit_review must be a valid integer!")
    try: papersolver_max_steps = int(args.papersolver_max_steps.lower()) if type(args.papersolver_max_steps) == str else args.papersolver_max_steps
    except Exception: raise Exception("args.papersolver_max_steps must be a valid integer!")
    try: mlesolver_max_steps = int(args.mlesolver_max_steps.lower()) if type(args.mlesolver_max_steps) == str else args.mlesolver_max_steps
    except Exception: raise Exception("args.mlesolver_max_steps must be a valid integer!")
    if parallel_labs and stop_after: raise ValueError("--stop-after does not support parallel-labs")
    if parallel_labs:
        num_parallel_labs = int(args.num_parallel_labs)
        print("="*20 , f"RUNNING {num_parallel_labs} LABS IN PARALLEL", "="*20)
    else: num_parallel_labs = 0

    if resume_lab is not None: research_topic = resume_lab.research_topic
    elif args.research_topic is None: research_topic = input("Please name an experiment idea for AgentLaboratory to perform: ")
    elif human_mode:
        research_topic = input(f"Research topic from the config:\n{args.research_topic}\nPress Enter to keep it, or type a new one: ").strip() or args.research_topic
    else: research_topic = args.research_topic

    task_notes_LLM = list()
    task_notes = args.task_notes
    for _task in task_notes:
        for _note in task_notes[_task]:
            task_notes_LLM.append({"phases": [_task.replace("-", " ")], "note": _note})
    model_note = experiment_model_note()
    if model_note is not None: task_notes_LLM.append(model_note)
    pending_notes = placeholder_subtasks(task_notes_LLM)
    if pending_notes:
        unreached = stop_after is not None and SUBTASKS.index(stop_after) < SUBTASKS.index(pending_notes[0])
        print(f"NOTE: placeholder task notes for {', '.join(pending_notes)}; "
              + (f"not reached with --stop-after '{stop_after}'." if unreached else
                 f"the run stops before '{pending_notes[0]}' (exit {EXIT_PLACEHOLDER_NOTES})."))

    if args.language != "English":
        task_notes_LLM.append(
            {"phases": list(SUBTASKS),
            "note": f"You should always write in the following language to converse and to write the report {args.language}"},
        )

    human_in_loop = {_subtask: human_mode for _subtask in SUBTASKS}

    try: git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: git_commit = "unknown"
    if fork_from:
        if parallel_labs: raise NotImplementedError("--fork-from forks single-lab runs only")
        run_root = start_run_dir(yaml_to_use, [
            f"Fork '{user_args.variant}' of {source_lab} (git {git_commit or 'unknown'}, config {yaml_to_use})",
            "Done: " + ", ".join(_s for _s in SUBTASKS if resume_lab.phase_status.get(_s))], variant=user_args.variant)
    elif resume_lab is not None:
        if parallel_labs: raise NotImplementedError("load-existing resumes single-lab runs only")
        run_root = start_run_dir(yaml_to_use, [
            f"Resumed from {resume_state} (git {git_commit or 'unknown'}, config {yaml_to_use})",
            "Done: " + ", ".join(_s for _s in SUBTASKS if resume_lab.phase_status.get(_s)),
            "Models: " + "; ".join(f"{_s}: {resume_lab.phase_models.get(_s)}" for _s in SUBTASKS)],
            run_root=os.path.dirname(os.path.normpath(resume_lab.lab_dir)))
    else: run_root = start_run_dir(yaml_to_use, [
        f"Config: {yaml_to_use} (git {git_commit or 'unknown'})",
        f"Research topic: {research_topic}",
        "Models: " + "; ".join(f"{_s}: {agent_models[_s]} (think {phase_think[_s]})" for _s in SUBTASKS),
        f"Reward model: {reward_model or 'loop model'}; review model: {review_model or 'report-refinement model'}"])
    if parallel_labs:
        remove_figures()
        GLOBAL_AGENTRXIV = AgentRxiv(model_str=lit_review_backend)
        # labs share the process environment, so parallel runs share one call log and one malformed log
        os.environ["AGENTLAB_CALL_LOG"] = os.path.join(run_root, "calls.jsonl")
        os.environ["AGENTLAB_MALFORMED_LOG"] = os.path.join(run_root, "malformed_responses.jsonl")
        os.environ["AGENTLAB_SOURCES_LOG"] = os.path.join(run_root, "sources.jsonl")
        os.environ["AGENTLAB_LIT_LOG"] = os.path.join(run_root, "lit_review.jsonl")
        from concurrent.futures import ThreadPoolExecutor, as_completed
        if not compile_pdf: raise Exception("PDF compilation must be used with agentRxiv!")
        def run_lab(parallel_lab_index):
            time_str = str()
            time_now = time.time()
            for _paper_index in range(num_papers_to_write):
                lab_dir = os.path.join(run_root, f"lab{parallel_lab_index}_paper{_paper_index}")
                os.mkdir(lab_dir)
                os.mkdir(os.path.join(lab_dir, "src"))
                os.mkdir(os.path.join(lab_dir, "tex"))
                lab_instance = LaboratoryWorkflow(
                    parallelized=True,
                    research_topic=research_topic,
                    notes=task_notes_LLM,
                    agent_model_backbone=agent_models,
                    phase_think=phase_think,
                    reward_model=reward_model,
                    review_model=review_model,
                    human_in_loop_flag=human_in_loop,
                    openai_api_key=None,
                    compile_pdf=compile_pdf,
                    num_papers_lit_review=num_papers_lit_review,
                    papersolver_max_steps=papersolver_max_steps,
                    mlesolver_max_steps=mlesolver_max_steps,
                    paper_index=_paper_index,
                    lab_index=parallel_lab_index,
                    except_if_fail=except_if_fail,
                    lab_dir=lab_dir,
                    agentRxiv=True,
                    agentrxiv_papers=args.agentrxiv_papers,
                    lit_review_sources=args.lit_review_sources,
                    local_library=args.local_library,
                    relevance_gate=args.relevance_gate
                )
                lab_instance.perform_research()
                time_str += str(time.time() - time_now) + " | "
                with open(os.path.join(run_root, f"agent_times_{parallel_lab_index}.txt"), "w") as f:
                    f.write(time_str)
                time_now = time.time()

        with ThreadPoolExecutor(max_workers=num_parallel_labs) as executor:
            futures = [executor.submit(run_lab, lab_idx) for lab_idx in range(num_parallel_labs)]
            for future in as_completed(futures):
                try: future.result()
                except Exception as e: print(f"Error in lab: {e}")

        raise NotImplementedError("Todo: implement parallel labs")
    elif fork_from:
        fork = fork_lab(source_lab, run_root)
        lab_direct = fork.lab_dir
        overrides = apply_fork_overrides(fork, agent_models, phase_think, reward_model, review_model)
        print("Model overrides for unfinished subtasks: " + ("; ".join(overrides) or "none (the YAML matches the saved lab)"))
        notes_refreshed = refresh_placeholder_notes(fork, task_notes_LLM)
        if notes_refreshed: print("Placeholder task notes replaced by the YAML's for: " + ", ".join(notes_refreshed))
        fork_record = {"variant": user_args.variant, "source_lab": source_lab, "source_state_sha256": sha256_file(resume_state),
                       "git": git_commit or "unknown", "config": yaml_to_use, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "done_before_fork": [_s for _s in SUBTASKS if fork.phase_status.get(_s)], "stop_after": stop_after,
                       "allow_short_review": user_args.allow_short_review, "notes_refreshed": notes_refreshed,
                       "models": {_s: fork.phase_models.get(_s) for _s in SUBTASKS},
                       "think": {_s: fork.phase_think.get(_s) for _s in SUBTASKS},
                       "reward_model": fork.reward_model, "review_model": fork.review_model, "model_overrides": overrides,
                       "source_unchanged": None, "finished": None}
        fork_json = os.path.join(lab_direct, "fork.json")
        with open(fork_json, "w") as f: json.dump(fork_record, f, indent=2)
        print(f"Forked {source_lab} into {lab_direct}")
        set_lab_logs(lab_direct)
        restore_figures(lab_direct)
        fork.stop_after = stop_after
        fork.allow_short_review = user_args.allow_short_review
        source_unchanged = False
        try:
            run_research(fork)
            for _fig in os.listdir("."):
                if _fig.startswith("Figure_") and _fig.endswith(".png"): shutil.copy(_fig, lab_direct)
        finally:
            diff = manifest_diff(source_manifest, tree_manifest(source_run))
            source_unchanged = not any(diff.values())
            fork_record.update({"source_unchanged": source_unchanged, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            if not source_unchanged: fork_record["source_diff"] = diff
            with open(fork_json, "w") as f: json.dump(fork_record, f, indent=2)
            if source_unchanged: print(f"Source run unchanged: {source_run} ({len(source_manifest)} files, sha256)")
            else: print(f"ERROR: the fork modified the source run {source_run}: {json.dumps(diff)}")
        if not source_unchanged: sys.exit(3)
    elif resume_lab is not None:
        lab_direct = resume_lab.lab_dir
        set_lab_logs(lab_direct)
        restore_figures(lab_direct)
        # set on every run, so a stop_after pickled with the saved lab never carries over
        resume_lab.stop_after = stop_after
        resume_lab.allow_short_review = user_args.allow_short_review
        notes_refreshed = refresh_placeholder_notes(resume_lab, task_notes_LLM)
        if notes_refreshed: print("Placeholder task notes replaced by the YAML's for: " + ", ".join(notes_refreshed))
        run_research(resume_lab)
        for _fig in os.listdir("."):
            if _fig.startswith("Figure_") and _fig.endswith(".png"): shutil.copy(_fig, lab_direct)
    else:
        # figures from earlier runs were copied into their run folders; clear the working directory
        remove_figures()
        if agentRxiv: GLOBAL_AGENTRXIV = AgentRxiv(lab_index, model_str=lit_review_backend)
        time_str = str()
        time_now = time.time()
        for _paper_index in range(num_papers_to_write):
            lab_direct = os.path.join(run_root, f"paper{_paper_index}_lab{lab_index}")
            os.makedirs(os.path.join(lab_direct, "src"))
            os.makedirs(os.path.join(lab_direct, "tex"))
            # per-call and malformed-response logs live in the run's output folder (phase_log.jsonl is written by the lab)
            set_lab_logs(lab_direct)
            lab = LaboratoryWorkflow(
                research_topic=research_topic,
                notes=task_notes_LLM,
                agent_model_backbone=agent_models,
                phase_think=phase_think,
                reward_model=reward_model,
                review_model=review_model,
                human_in_loop_flag=human_in_loop,
                openai_api_key=None,
                compile_pdf=compile_pdf,
                num_papers_lit_review=num_papers_lit_review,
                papersolver_max_steps=papersolver_max_steps,
                mlesolver_max_steps=mlesolver_max_steps,
                paper_index=_paper_index,
                except_if_fail=except_if_fail,
                agentRxiv=False,
                lab_index=lab_index,
                lab_dir=lab_direct,
                lit_review_sources=args.lit_review_sources,
                local_library=args.local_library,
                relevance_gate=args.relevance_gate
            )
            lab.stop_after = stop_after
            lab.allow_short_review = user_args.allow_short_review
            stopped = run_research(lab)
            # experiment code writes figures to the working directory; keep the ones the report references
            for _fig in os.listdir("."):
                if _fig.startswith("Figure_") and _fig.endswith(".png"): shutil.copy(_fig, lab_direct)
            time_str += str(time.time() - time_now) + " | "
            with open(os.path.join(run_root, f"agent_times_{lab_index}.txt"), "w") as f:
                f.write(time_str)
            time_now = time.time()
            if stopped: break







"""
@@@@@@@@@@@@@@@ CHECKLIST @@@@@@@@@@@@@@@ 
Practical:
----------
- Make a better config system (YAML?)

Advancements:
-------------
- Make the ability to have agents build on top of their own research
- Run agent labs in parallel (asynch) 

"""







