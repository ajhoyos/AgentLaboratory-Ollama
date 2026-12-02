"""
Offline tests for the writer experiment code (experiment_plans/writer_reviewer.md), with stubbed models only: no GPU,
no Ollama, no network. Each test runs in its own temporary working directory, so results/runs and Figure_*.png in the
repo are never touched.

  stop-after   --stop-after saves the state and stops cleanly after the named subtask; bad names fail with a hint
  fork         ai_lab_repo.py --fork-from runs a copy of a toy saved lab in its own run folder (real main block,
               stubbed models and paper-solver): the source run is unchanged, logs and state land in the fork, a fork
               that writes into the source exits 3, and --stop-after works on a fork; the YAML's models replace the
               saved ones for unfinished subtasks only, and report refinement writes refinement_reviews.jsonl
  score-papers scripts/score_papers.py on two toy forks (one per writer): the writer's own reviews are reused, the
               other model scores fresh, grouped by scorer with the loaded model first; a rerun makes no calls
               (cache); --rescore-all re-reviews the reused ones; the self-preference deltas match the stub's scores
  output-cap   review and scoring calls send max_tokens (inference.SCORING_MAX_TOKENS) to Ollama; a reply stopped at
               the cap is logged as output_cap with a warning, a length stop below it stays context_full
  section-search paper-solver citation search uses the literature review's backend (PaperSearch for multi, ArxivSearch
               for arxiv); a source that gave up falls back to the literature-review papers and stops further searches
  backends     only ollama:<tag> runs: anthropic: is refused until its budget guard exists, OpenAI/Gemini/DeepSeek names
               are unknown; query_model refuses them before any request, and ai_lab_repo.py fails at startup with no run folder
  short-review a literature review with fewer than half of num-papers-lit-review papers stops before plan formulation
               (state saved, exit 4), also on resume; --allow-short-review goes on; the real main block with a stub
               model that never adds a paper exits 4, and a resume with --allow-short-review runs plan formulation
  placeholder-notes a subtask with a 'PLACEHOLDER:' task note stops the run before it (state saved, exit 5); on a
               resume the YAML's notes replace a saved placeholder (lab and agents), and the run goes on; every
               config in experiment_configs/ that uses placeholders has them on exactly the subtasks after plan
               formulation, with real notes for the literature review and plan formulation

Exit code: 0 all passed, 1 any failed.

Usage (from the repo root):
    python scripts/test_writer_reviewer.py
"""
import os
import sys
import glob
import json
import pickle
import shutil
import tempfile
import traceback
import subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import ai_lab_repo
from ai_lab_repo import LaboratoryWorkflow, SUBTASKS

TOY_MODELS = {_s: "ollama:toy-coder" for _s in SUBTASKS}
TOY_MODELS.update({"plan formulation": "ollama:toy-a", "results interpretation": "ollama:toy-a",
                   "report writing": "ollama:toy-a", "report refinement": "ollama:toy-a"})


class ToyLab(LaboratoryWorkflow):
    """Every subtask is a no-op that records its run; module-level so it pickles."""
    def _done(self, name):
        self.ran = getattr(self, "ran", []) + [name]
        return False
    def literature_review(self):
        # toy_papers (default: all of them) fake papers, so the short-review guard sees a full review
        self.phd.lit_review = [{"arxiv_id": f"toy.{_i}", "summary": "toy"}
                               for _i in range(getattr(self, "toy_papers", self.num_papers_lit_review))]
        return self._done("literature review")
    def plan_formulation(self): return self._done("plan formulation")
    def data_preparation(self): return self._done("data preparation")
    def running_experiments(self): return self._done("running experiments")
    def results_interpretation(self): return self._done("results interpretation")
    def report_writing(self): return self._done("report writing")
    def report_refinement(self): return self._done("report refinement")


def toy_lab(lab_dir, cls=ToyLab, models=None, notes=None):
    os.makedirs(os.path.join(lab_dir, "src"), exist_ok=True)
    os.makedirs(os.path.join(lab_dir, "tex"), exist_ok=True)
    models = dict(models or TOY_MODELS)
    think = {_s: (False if _s == "report writing" else True if models[_s].endswith("toy-a") else None) for _s in SUBTASKS}
    return cls(research_topic="toy topic", openai_api_key=None, agent_model_backbone=models, phase_think=think,
               notes=list(notes or []), human_in_loop_flag={_s: False for _s in SUBTASKS}, compile_pdf=False, lab_dir=lab_dir)


# Runs ai_lab_repo.py's real main block in a subprocess with stubbed Ollama endpoints, model calls and paper-solver.
HARNESS = r'''
import os, sys, json, runpy
REPO = sys.argv[1]
sys.path.insert(0, REPO)
import requests, inference

class _Resp:
    status_code = 200
    def json(self):
        loaded = [_n for _n in os.environ.get("STUB_PS", "").split(",") if _n]
        return {"capabilities": ["completion", "thinking"], "models": [{"name": _n, "model": _n} for _n in loaded]}
    def raise_for_status(self): pass
requests.post = lambda *a, **k: _Resp()
requests.get = lambda *a, **k: _Resp()

SCORES = json.loads(os.environ.get("STUB_SCORES", "{}"))

def review_text(model, system_prompt, prompt):
    # Overall depends on the scorer and on whose paper it is (the title names the writer)
    writer = prompt.split("Toy paper by ", 1)[1].split("}", 1)[0] if "Toy paper by " in prompt else "?"
    overall = SCORES.get(f"{model}|{writer}", 5)
    fields = {"Summary": "s", "Strengths": [], "Weaknesses": [], "Originality": 2, "Quality": 2, "Clarity": 2,
              "Significance": 2, "Questions": [], "Limitations": [], "Ethical Concerns": False, "Soundness": 2,
              "Presentation": 2, "Contribution": 2, "Overall": overall, "Confidence": 3, "Decision": "Reject"}
    return "THOUGHT:\nstub\n\nREVIEW JSON:\n```json\n" + json.dumps(fields) + "\n```"

def stub_query_model(model_str, prompt, system_prompt, think=None, log_info=None, **kw):
    rec = {"model": model_str, "think": inference.resolve_think(think), "phase": inference.current_phase(),
           "where": (log_info or {}).get("where"), "system": system_prompt[:400], "max_tokens": kw.get("max_tokens"),
           "marks": [_m for _m in os.environ.get("STUB_MARKS", "").split("|") if _m and _m in system_prompt + prompt]}
    with open(os.environ["STUB_LOG"], "a") as f: f.write(json.dumps(rec) + "\n")
    inference.log_call({**rec, "ok": True})
    # STUB_MALFORMED_FIRST: the first scoring reply of the process is malformed (exercises the malformed log + repair)
    global _MALFORMED_SENT
    if os.environ.get("STUB_MALFORMED_FIRST") and not _MALFORMED_SENT and (log_info or {}).get("where") == "get_score/review":
        _MALFORMED_SENT = True
        return "not a review"
    return review_text(model_str, system_prompt, prompt)
_MALFORMED_SENT = False
inference.query_model = stub_query_model

import papersolver
class FakeSolver:
    def __init__(self, llm_str, save_loc=None, reward_llm=None, reward_think=None, **kw):
        self.save_loc = save_loc
        rec = {"llm_str": llm_str, "reward_llm": reward_llm, "reward_think": reward_think, "save_loc": save_loc,
               "thread_think": inference.resolve_think(None), "phase": inference.current_phase(),
               "paper_sources": kw.get("paper_sources")}
        with open(os.environ["SOLVER_LOG"], "a") as f: f.write(json.dumps(rec) + "\n")
        self.best_report = [[["\\title{Toy paper by " + llm_str + "}", "body"], 5.0]]
    def initial_solve(self):
        with open(os.path.join(self.save_loc, "tex", "temp.tex"), "w") as f: f.write("toy")
        if os.getenv("TAMPER"):
            with open(os.path.join(os.environ["TAMPER"], "tampered.txt"), "w") as f: f.write("x")
    def solve(self): pass
papersolver.PaperSolver = FakeSolver

if sys.argv[2] == "--score":
    sys.argv = [os.path.join(REPO, "scripts", "score_papers.py")] + sys.argv[3:]
    runpy.run_path(sys.argv[0], run_name="__main__")
else:
    sys.argv = [os.path.join(REPO, "ai_lab_repo.py")] + sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")
'''

FORK_YAML = """
copilot-mode: False
research-topic: "toy topic"
llm-backend: "ollama:toy-coder"
phase-backends:
  plan formulation:       {{model: "ollama:toy-a", think: on}}
  results interpretation: {{model: "ollama:toy-a", think: on}}
  report writing:         {{model: "ollama:{writer}", think: off}}
  report refinement:      {{model: "ollama:{writer}", think: on}}
num-papers-to-write: 1
papersolver-max-steps: 1
lab-index: 1
compile-latex: False
"""


def pickle_as_main(obj, path):
    """Pickle a lab the way ai_lab_repo.py run as __main__ saves it (class __main__.LaboratoryWorkflow)."""
    import __main__
    cls = LaboratoryWorkflow
    old, had = cls.__module__, hasattr(__main__, "LaboratoryWorkflow")
    __main__.LaboratoryWorkflow, cls.__module__ = cls, "__main__"
    try:
        with open(path, "wb") as f: pickle.dump(obj, f)
    finally:
        cls.__module__ = old
        if not had: del __main__.LaboratoryWorkflow


def load_main_pickle(path):
    import __main__
    __main__.LaboratoryWorkflow = LaboratoryWorkflow
    with open(path, "rb") as f: return pickle.load(f)


def make_source_run(tmp, name="20990101-000000_toybase"):
    """A saved lab finished through results interpretation, with logs, figures, src/ and tex/, like a --stop-after run."""
    lab_dir = os.path.join("results", "runs", name, "paper0_lab1")
    lab = toy_lab(lab_dir, cls=LaboratoryWorkflow)
    for _s in SUBTASKS[:5]: lab.phase_status[_s] = True
    lab.phd.plan = "toy plan"
    lab.set_agent_attr("plan", "toy plan")
    pickle_as_main(lab, os.path.join(lab_dir, "state.pkl"))
    for _rel, _text in (("src/run_experiments.py", "print(1)"), ("tex/temp.tex", "base"), ("Figure_1.png", "png"),
                        ("calls.jsonl", json.dumps({"phase": "literature review"}) + "\n"),
                        ("phase_log.jsonl", json.dumps({"subtask": "literature review"}) + "\n"), ("../run.log", "base log\n"),
                        ("../config.yaml", "base: 1\n")):
        with open(os.path.join(lab_dir, _rel), "w") as f: f.write(_text)
    return lab_dir


def run_harness(tmp, args, env_extra=None):
    harness = os.path.join(tmp, "harness.py")
    if not os.path.exists(harness):
        with open(harness, "w") as f: f.write(HARNESS)
    env = {**os.environ, "STUB_LOG": os.path.join(tmp, "stub_calls.jsonl"), "SOLVER_LOG": os.path.join(tmp, "solver.jsonl"),
           **(env_extra or {})}
    for _k in ("AGENTLAB_CALL_LOG", "AGENTLAB_MALFORMED_LOG", "AGENTLAB_SOURCES_LOG", "AGENTLAB_LIT_LOG", "OLLAMA_THINK"): env.pop(_k, None)
    for _f in ("stub_calls.jsonl", "solver.jsonl"):
        if os.path.exists(os.path.join(tmp, _f)): os.remove(os.path.join(tmp, _f))
    proc = subprocess.run([sys.executable, harness, REPO_ROOT] + args, cwd=tmp, env=env, capture_output=True, text=True, timeout=600)
    return proc, read_jsonl(os.path.join(tmp, "stub_calls.jsonl")), read_jsonl(os.path.join(tmp, "solver.jsonl"))


def write_yaml(tmp, writer, name):
    path = os.path.join(tmp, f"{name}.yaml")
    with open(path, "w") as f: f.write(FORK_YAML.format(writer=writer))
    return path


def fork_dirs(variant_glob):
    return sorted(glob.glob(os.path.join("results", "runs", variant_glob)))


def read_jsonl(path):
    if not os.path.exists(path): return []
    with open(path) as f: return [json.loads(_l) for _l in f if _l.strip()]


def test_stop_after(tmp):
    lab = toy_lab(os.path.join(tmp, "lab"))
    lab.stop_after = "results interpretation"
    assert ai_lab_repo.run_research(lab) is True, "run_research should report the stop"
    assert lab.ran == SUBTASKS[:5], lab.ran
    assert all(lab.phase_status[_s] for _s in SUBTASKS[:5]), lab.phase_status
    assert not any(lab.phase_status[_s] for _s in SUBTASKS[5:]), lab.phase_status
    assert os.path.exists(os.path.join(tmp, "lab", "state.pkl")), "no state.pkl"
    phases = [_p["subtask"] for _p in read_jsonl(os.path.join(tmp, "lab", "phase_log.jsonl"))]
    assert phases == SUBTASKS[:5], phases
    # without stop_after it runs to the end
    lab2 = toy_lab(os.path.join(tmp, "lab2"))
    lab2.stop_after = None
    assert ai_lab_repo.run_research(lab2) is False
    assert lab2.ran == SUBTASKS, lab2.ran
    try:
        ai_lab_repo.check_subtask_name("results interpretaton", "--stop-after")
        raise AssertionError("a misspelled subtask was accepted")
    except ValueError as e:
        assert "Did you mean 'results interpretation'" in str(e), e


def test_fork(tmp):
    import ai_lab_repo as m
    source_lab = make_source_run(tmp)
    source_run = os.path.dirname(source_lab)
    before = m.tree_manifest(source_run)
    yaml_path = write_yaml(tmp, "toy-b", "wrtoy")
    proc, calls, solver = run_harness(tmp, ["--yaml-location", yaml_path, "--fork-from", source_lab, "--variant", "r1"])
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-3000:]
    assert m.tree_manifest(source_run) == before, "source run changed"
    runs = fork_dirs("*_wrtoy_r1")
    assert len(runs) == 1, runs
    fork_lab = os.path.join(runs[0], "paper0_lab1")
    for _f in ("state.pkl", "fork.json", "report.txt", "readme.md", "src/run_experiments.py", "tex/temp.tex", "Figure_1.png",
               "../run.log", "../config.yaml"):
        assert os.path.exists(os.path.join(fork_lab, _f)), f"fork lacks {_f}"
    record = json.load(open(os.path.join(fork_lab, "fork.json")))
    assert record["source_unchanged"] is True and record["variant"] == "r1", record
    assert record["source_state_sha256"] == m.sha256_file(os.path.join(source_lab, "state.pkl")), record
    assert record["done_before_fork"] == SUBTASKS[:5], record
    phases = [_p["subtask"] for _p in read_jsonl(os.path.join(fork_lab, "phase_log.jsonl"))]
    assert phases == ["report writing", "report refinement"], phases
    logged = {_c.get("phase") for _c in read_jsonl(os.path.join(fork_lab, "calls.jsonl"))}
    assert logged <= {"report writing", "report refinement"} and logged, logged
    assert "base log" not in open(os.path.join(runs[0], "run.log")).read(), "fork run.log holds the source log"
    lab = load_main_pickle(os.path.join(fork_lab, "state.pkl"))
    assert os.path.normpath(lab.lab_dir) == os.path.normpath(fork_lab), lab.lab_dir
    # report refinement does not mark itself done (unchanged upstream behaviour)
    assert all(lab.phase_status[_s] for _s in SUBTASKS[:6]), lab.phase_status
    assert len(solver) == 1 and solver[0]["save_loc"] == lab.lab_dir, solver
    check_fork_models(solver, calls, lab)

    # a fork that writes into the source run fails with exit status 3 and names the file
    proc, _, _ = run_harness(tmp, ["--yaml-location", yaml_path, "--fork-from", source_lab, "--variant", "r2"], {"TAMPER": source_lab})
    out = proc.stdout + proc.stderr
    assert proc.returncode == 3, (proc.returncode, out[-3000:])
    assert "tampered.txt" in out and "modified the source run" in out, out[-2000:]
    record = json.load(open(os.path.join(fork_dirs("*_wrtoy_r2")[0], "paper0_lab1", "fork.json")))
    assert record["source_unchanged"] is False and "paper0_lab1/tampered.txt" in record["source_diff"]["added"], record
    os.remove(os.path.join(source_lab, "tampered.txt"))
    assert m.tree_manifest(source_run) == before

    # --stop-after on a fork: report writing only, exit 0
    proc, calls, _ = run_harness(tmp, ["--yaml-location", yaml_path, "--fork-from", source_lab, "--variant", "r3",
                                       "--stop-after", "report writing"])
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-3000:]
    assert "Stopped after 'report writing'" in out, out[-2000:]
    fork_lab = os.path.join(fork_dirs("*_wrtoy_r3")[0], "paper0_lab1")
    phases = [_p["subtask"] for _p in read_jsonl(os.path.join(fork_lab, "phase_log.jsonl"))]
    assert phases == ["report writing"], phases
    assert not any(_c["phase"] == "report refinement" for _c in calls), calls
    assert m.tree_manifest(source_run) == before

    # argument checks
    for args, msg in ((["--fork-from", source_lab], "needs --variant"), (["--variant", "x"], "only used with --fork-from"),
                      (["--fork-from", source_lab, "--variant", "x", "--load-existing-path", source_lab], "cannot be combined")):
        proc, _, _ = run_harness(tmp, ["--yaml-location", yaml_path] + args)
        assert proc.returncode != 0 and msg in proc.stdout + proc.stderr, (args, (proc.stdout + proc.stderr)[-1500:])


def check_fork_models(solver, calls, lab):
    """The YAML's writer (toy-b) replaces the saved toy-a for the unfinished subtasks; finished ones keep theirs."""
    s = solver[0]
    assert s["llm_str"] == "ollama:toy-b" and s["reward_llm"] is None and s["thread_think"] is False, solver
    assert s["paper_sources"] == "multi", solver
    writing = [_c for _c in calls if _c["phase"] == "report writing"]
    assert writing and all(_c["model"] == "ollama:toy-b" and _c["think"] is False for _c in writing), writing
    refinement = [_c for _c in calls if _c["phase"] == "report refinement"]
    assert len(refinement) == 3 and all(_c["model"] == "ollama:toy-b" and _c["think"] is True for _c in refinement), refinement
    assert lab.phase_models["results interpretation"] == "ollama:toy-a" and lab.phase_models["report writing"] == "ollama:toy-b"
    assert lab.model_backbone["report writing"] == "ollama:toy-b"
    reviews = read_jsonl(os.path.join(lab.lab_dir, "refinement_reviews.jsonl"))
    assert len(reviews) == 1, reviews
    r = reviews[0]
    import hashlib
    with open(os.path.join(lab.lab_dir, "report.txt")) as f: report = f.read()
    assert r["model"] == "ollama:toy-b" and r["think"] is True, r
    assert r["report_sha256"] == hashlib.sha256(report.encode()).hexdigest(), "report hash does not match report.txt"
    assert r["plan_sha256"] == hashlib.sha256(b"toy plan").hexdigest(), r
    assert [_x["persona"] for _x in r["reviews"]] == __import__("agents").REVIEWER_PERSONAS
    assert all(_x["valid"] and isinstance(_x["score"], float) for _x in r["reviews"]), r["reviews"]
    record = json.load(open(os.path.join(lab.lab_dir, "fork.json")))
    assert any(_o.startswith("report writing: ollama:toy-a") for _o in record["model_overrides"]), record


def composite(overall):
    """get_score's composite for the stub review (every other rating fixed: 2/4, Confidence 3/5)."""
    return (0.1 * 0.5 + 0.2 * 0.5 + 0.1 * 0.6 + 0.4 * 0.5 + 1.0 * overall / 10 + 0.1 * 0.5 * 4) / 2.2 * 10


def test_score_papers(tmp):
    import ai_lab_repo as m
    a, b = "ollama:toy-a", "ollama:toy-b"
    # Overall each scorer gives each writer's paper: a prefers its own by 3, b by 1
    overall = {f"{a}|{a}": 7, f"{a}|{b}": 4, f"{b}|{b}": 6, f"{b}|{a}": 5}
    env = {"STUB_SCORES": json.dumps(overall)}
    source_lab = make_source_run(tmp)
    before = m.tree_manifest(os.path.dirname(source_lab))
    for writer, name in (("toy-a", "wra"), ("toy-b", "wrb")):
        proc, _, _ = run_harness(tmp, ["--yaml-location", write_yaml(tmp, writer, name), "--fork-from", source_lab, "--variant", "r1"], env)
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    assert m.tree_manifest(os.path.dirname(source_lab)) == before
    runs = fork_dirs("*_wra_r1") + fork_dirs("*_wrb_r1")
    score = lambda extra, prefix: run_harness(tmp, ["--score"] + runs + ["--models", a, b, "--cache-dir", os.path.join(tmp, "cache"),
                                                                           "--out-prefix", os.path.join(tmp, prefix)] + extra, {**env, "STUB_PS": "toy-b"})

    proc, calls, _ = score([], "first")
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-3000:]
    assert [_c["model"] for _c in calls] == [b] * 3 + [a] * 3, [_c["model"] for _c in calls]
    assert all(_c["think"] is True for _c in calls), calls
    assert all(_c["max_tokens"] == __import__("inference").SCORING_MAX_TOKENS for _c in calls), calls
    assert all("Toy paper by ollama:toy-a" not in _c["system"] for _c in calls)  # the paper is in the prompt, not the system
    res = json.load(open(os.path.join(tmp, "first.json")))
    assert res["scorers"] == [b, a], res["scorers"]
    assert res["sources"] == {"refinement": 6, "cache": 0, "fresh": 6}, res["sources"]
    d = res["deltas"]
    assert abs(d[f"overall|{a}"] - 3) < 1e-9 and abs(d[f"overall|{b}"] - 1) < 1e-9 and abs(d["overall|sum"] - 4) < 1e-9, d
    assert abs(d[f"score|{a}"] - (composite(7) - composite(4))) < 1e-6, d
    assert abs(d[f"score|{b}"] - (composite(6) - composite(5))) < 1e-6, d
    assert abs(res["means"][f"score|{a}|{b}"] - composite(5)) < 1e-6, res["means"]
    with open(os.path.join(tmp, "first.csv")) as f: assert len(f.read().strip().splitlines()) == 1 + 12
    assert "Self-preference" in open(os.path.join(tmp, "first.md")).read()

    proc, calls, _ = score([], "again")
    assert proc.returncode == 0 and calls == [], calls
    assert json.load(open(os.path.join(tmp, "again.json")))["sources"] == {"refinement": 6, "cache": 6, "fresh": 0}

    # malformed replies and the call log go next to the output, never to the working directory
    proc, calls, _ = run_harness(tmp, ["--score"] + runs + ["--models", a, b, "--cache-dir", os.path.join(tmp, "cache_m"),
                                       "--out-prefix", os.path.join(tmp, "out", "malformed")], {**env, "STUB_PS": "toy-b", "STUB_MALFORMED_FIRST": "1"})
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    bad = read_jsonl(os.path.join(tmp, "out", "malformed_malformed.jsonl"))
    assert len(bad) == 1 and bad[0]["response"] == "not a review" and bad[0]["where"] == "get_score/review", bad
    assert len(calls) == 7, len(calls)  # 6 fresh reviews + 1 repair call
    assert len(read_jsonl(os.path.join(tmp, "out", "malformed_calls.jsonl"))) == 7
    assert not glob.glob(os.path.join(tmp, "**", "malformed_responses.jsonl"), recursive=True), "malformed log in the working directory"
    assert json.load(open(os.path.join(tmp, "out", "malformed.json")))["sources"]["fresh"] == 6

    proc, calls, _ = score(["--rescore-all"], "rescore")
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    assert sorted(_c["model"] for _c in calls) == [a] * 3 + [b] * 3, calls
    res = json.load(open(os.path.join(tmp, "rescore.json")))
    assert res["sources"] == {"refinement": 0, "cache": 6, "fresh": 6}, res["sources"]
    assert abs(res["deltas"]["overall|sum"] - 4) < 1e-9, res["deltas"]


class _FakeCompletions:
    """Stands in for the OpenAI client Ollama is reached through: records kwargs, returns a chosen stop."""
    def __init__(self, finish_reason, completion_tokens, content="SCORE: 1"):
        self.finish_reason, self.completion_tokens, self.content, self.sent = finish_reason, completion_tokens, content, []
    def create(self, **kwargs):
        from types import SimpleNamespace as NS
        self.sent.append(kwargs)
        return NS(usage=NS(prompt_tokens=50, completion_tokens=self.completion_tokens),
                  choices=[NS(finish_reason=self.finish_reason, message=NS(content=self.content))])


def test_output_cap(tmp):
    import io, contextlib, inference
    cap = inference.SCORING_MAX_TOKENS
    assert cap == 16384 or os.getenv("AGENTLAB_SCORING_MAX_TOKENS"), cap
    log = os.path.join(tmp, "calls.jsonl")
    old_client, old_log = inference._ollama_client, os.environ.get("AGENTLAB_CALL_LOG")
    os.environ["AGENTLAB_CALL_LOG"] = log

    def call(fake, **kw):
        from types import SimpleNamespace as NS
        inference._ollama_client = lambda: NS(chat=NS(completions=fake))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            inference.query_model("ollama:toy", "prompt", "system", print_cost=False, think=True, **kw)
        return out.getvalue(), read_jsonl(log)[-1]
    try:
        # stopped at the cap: output_cap, not context_full
        fake = _FakeCompletions("length", cap)
        out, rec = call(fake, max_tokens=cap)
        assert fake.sent[-1]["max_tokens"] == cap, fake.sent
        assert rec.get("output_cap") is True and not rec.get("context_full") and rec["max_tokens"] == cap, rec
        assert "WARNING OUTPUT_CAP" in out and f"{cap}-token output cap" in out, out
        # a length stop below the cap is the context limit
        fake = _FakeCompletions("length", 900)
        out, rec = call(fake, max_tokens=cap)
        assert rec.get("context_full") is True and not rec.get("output_cap"), rec
        assert "WARNING CONTEXT_FULL" in out and "OUTPUT_CAP" not in out, out
        # no cap: nothing is sent, a length stop is context_full
        fake = _FakeCompletions("length", 60000)
        out, rec = call(fake)
        assert "max_tokens" not in fake.sent[-1] and rec.get("context_full") is True and "max_tokens" not in rec, (fake.sent, rec)
        # a normal stop under the cap: no flag
        fake = _FakeCompletions("stop", 2000)
        out, rec = call(fake, max_tokens=cap)
        assert not rec.get("output_cap") and not rec.get("context_full") and "WARNING" not in out, (rec, out)
        # the scoring callers pass the cap: get_score (reviews, paper-solver), mle-solver reward, lit-review judge
        import agents, mlesolver
        seen = []
        orig = agents.query_model_checked, mlesolver.query_model_checked
        def recorder(*a, **kw):
            seen.append(kw.get("max_tokens"))
            raise RuntimeError("stop here")
        agents.query_model_checked = mlesolver.query_model_checked = recorder
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                agents.get_score("plan", "latex", "ollama:toy", attempts=1)
                mlesolver.get_score("plan", "code", "out", "ollama:toy", attempts=1)
        finally: agents.query_model_checked, mlesolver.query_model_checked = orig
        assert seen == [cap, cap], seen
        with open(os.path.join(REPO_ROOT, "scripts", "eval_lit_review.py")) as f:
            assert "max_tokens=SCORING_MAX_TOKENS" in f.read(), "eval_lit_review judge does not pass the cap"
    finally:
        inference._ollama_client = old_client
        if old_log is None: os.environ.pop("AGENTLAB_CALL_LOG", None)
        else: os.environ["AGENTLAB_CALL_LOG"] = old_log


class _FakeSearch:
    def __init__(self, results): self.results, self.queries = list(results), []
    def find_papers_by_str(self, query, N=20):
        self.queries.append(query)
        r = self.results.pop(0)
        if isinstance(r, Exception): raise r
        return r


def test_section_search(tmp):
    import io, contextlib, papersolver, paper_sources, tools
    lit = [{"arxiv_id": "2201.11903", "summary": "chain of thought"}]
    make = lambda src="multi": papersolver.PaperSolver(llm_str="ollama:toy", lit_review=lit, topic="t", plan="p", paper_sources=src)
    assert isinstance(make("multi").search_engine(), paper_sources.PaperSearch)
    assert isinstance(make("arxiv").search_engine(), tools.ArxivSearch)
    assert isinstance(papersolver.PaperSolver(llm_str="ollama:toy").search_engine(), paper_sources.PaperSearch)
    orig = papersolver.query_model
    papersolver.query_model = lambda **kw: "toy query"
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            solver = make()
            # results come back as the engine gives them (S2 or its arXiv fallback)
            assert solver.find_section_papers(_FakeSearch(["Title: A\nPaper ID: 10.1/x\n"]), "methods") == "Title: A\nPaper ID: 10.1/x\n"
            # no results, then every source gave up: literature-review papers, and no further searches
            eng = _FakeSearch([None, tools.SourceRateLimited("Semantic Scholar and arXiv gave up")])
            papers = solver.find_section_papers(eng, "introduction")
            assert "Paper ID: 2201.11903" in papers and len(eng.queries) == 2, (papers, eng.queries)
            assert solver.search_unavailable is True
            eng2 = _FakeSearch(["never"])
            assert "2201.11903" in solver.find_section_papers(eng2, "discussion") and eng2.queries == []
        assert "paper search for introduction gave up" in out.getvalue(), out.getvalue()
    finally: papersolver.query_model = orig


def test_backends(tmp):
    import inference
    inference.check_model_backend("ollama:qwen3.8:27b", "x")
    for model, msg in (("anthropic:claude-sonnet-5-5", "budget guard"), ("gpt-4o", "unknown model backend"),
                       ("o3-mini", "unknown model backend"), ("deepseek-chat", "unknown model backend"),
                       ("gemini-1.5-pro", "unknown model backend"), ("ollama:", "unknown model backend")):
        try:
            inference.check_model_backend(model, "phase-backends.report writing")
            raise AssertionError(f"{model} was accepted")
        except ValueError as e: assert msg in str(e) and "phase-backends.report writing" in str(e), e
    # query_model refuses before any request (the client must not be built)
    old = inference._ollama_client
    inference._ollama_client = lambda: (_ for _ in ()).throw(AssertionError("a request was attempted"))
    try:
        for model in ("gpt-4o", "anthropic:claude-sonnet-5-5"):
            try:
                inference.query_model(model, "p", "s", print_cost=False)
                raise AssertionError(f"query_model accepted {model}")
            except inference.UnknownModelError as e: assert "query_model" in str(e), e
    finally: inference._ollama_client = old
    # ai_lab_repo.py fails at startup, before creating a run folder
    for model, msg in (("gpt-4o", "unknown model backend 'gpt-4o'"), ("anthropic:claude-sonnet-5-5", "budget guard")):
        path = os.path.join(tmp, "bad.yaml")
        with open(path, "w") as f:
            f.write(f'copilot-mode: False\nresearch-topic: "t"\nllm-backend: "ollama:toy-coder"\n'
                    f'phase-backends:\n  report writing: "{model}"\napi-key: "sk-old"\n')
        proc, calls, _ = run_harness(tmp, ["--yaml-location", path])
        out = proc.stdout + proc.stderr
        assert proc.returncode != 0 and msg in out and "phase-backends.report writing" in out, out[-2000:]
        assert "api-key in" in out and "is ignored" in out, out[-2000:]
        assert not os.path.exists(os.path.join(tmp, "results", "runs")) and calls == [], "a run started"


SHORT_YAML = """
copilot-mode: False
research-topic: "toy topic"
llm-backend: "ollama:toy-coder"
num-papers-lit-review: 4
num-papers-to-write: 1
lab-index: 1
compile-latex: False
"""


def test_short_review(tmp):
    # unit: the guard on a toy lab, 12 papers wanted
    for papers, allow, expect_exit in ((5, False, True), (6, False, False), (5, True, False), (0, False, True)):
        lab_dir = os.path.join(tmp, f"lab_{papers}_{allow}")
        lab = toy_lab(lab_dir)
        lab.num_papers_lit_review, lab.toy_papers, lab.allow_short_review = 12, papers, allow
        lab.stop_after = "plan formulation"
        try:
            stopped = ai_lab_repo.run_research(lab)
            assert not expect_exit, f"{papers} papers (allow {allow}) did not stop"
            assert stopped and lab.ran == SUBTASKS[:2], lab.ran
        except SystemExit as e:
            assert expect_exit, f"{papers} papers (allow {allow}) stopped"
            assert e.code == ai_lab_repo.EXIT_SHORT_REVIEW, e.code
            assert lab.ran == ["literature review"], lab.ran
            with open(os.path.join(lab_dir, "state.pkl"), "rb") as f: saved = pickle.load(f)
            assert saved.phase_status["literature review"] and not saved.phase_status.get("plan formulation"), saved.phase_status
            assert len(saved.phd.lit_review) == papers
    # real main block: the stub model never adds a paper
    path = os.path.join(tmp, "shorttoy.yaml")
    with open(path, "w") as f: f.write(SHORT_YAML)
    proc, calls, _ = run_harness(tmp, ["--yaml-location", path])
    out = proc.stdout + proc.stderr
    assert proc.returncode == 4, out[-3000:]
    runs = fork_dirs("*_shorttoy")
    assert len(runs) == 1, runs
    lab_dir = os.path.join(runs[0], "paper0_lab1")
    assert os.path.exists(os.path.join(lab_dir, "state.pkl")), "no state.pkl"
    log = open(os.path.join(runs[0], "run.log")).read()
    assert "WARNING SHORT_REVIEW: the literature review added 0 of 4 papers" in log, log[-2000:]
    assert "ran out of steps" in log, log[-2000:]
    assert calls and all(_c["phase"] == "literature review" for _c in calls), {_c["phase"] for _c in calls}
    # a resume stops again; with --allow-short-review it runs plan formulation
    proc, calls, _ = run_harness(tmp, ["--yaml-location", path, "--load-existing-path", lab_dir])
    assert proc.returncode == 4 and not calls, (proc.stdout + proc.stderr)[-3000:]
    proc, calls, _ = run_harness(tmp, ["--yaml-location", path, "--load-existing-path", lab_dir, "--allow-short-review",
                                       "--stop-after", "plan formulation"])
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "Stopped after 'plan formulation'" in out, out[-3000:]
    assert {_c["phase"] for _c in calls} == {"plan formulation"}, {_c["phase"] for _c in calls}
    phases = [_p["subtask"] for _p in read_jsonl(os.path.join(lab_dir, "phase_log.jsonl"))]
    assert phases == ["literature review", "plan formulation"], phases


PLACEHOLDER = {"phases": ["data preparation"], "note": "PLACEHOLDER: no notes yet"}
PLACEHOLDER_YAML = """
copilot-mode: False
research-topic: "toy topic"
llm-backend: "ollama:toy-coder"
num-papers-to-write: 1
lab-index: 1
compile-latex: False
task-notes:
  data-preparation:
    - '{note}'
"""


def yaml_notes(path):
    """Task notes of a YAML, built the way ai_lab_repo.py's main block builds them."""
    args = ai_lab_repo.parse_yaml(path)
    return [{"phases": [_t.replace("-", " ")], "note": _n} for _t in args.task_notes for _n in args.task_notes[_t]]


def test_placeholder_notes(tmp):
    m = ai_lab_repo
    # unit: the run stops before data preparation, with the state saved after plan formulation
    lab_dir = os.path.join(tmp, "lab")
    lab = toy_lab(lab_dir, notes=[PLACEHOLDER, {"phases": ["plan formulation"], "note": "real plan note"}])
    lab.stop_after = None
    try:
        m.run_research(lab)
        raise AssertionError("the placeholder did not stop the run")
    except SystemExit as e: assert e.code == m.EXIT_PLACEHOLDER_NOTES, e.code
    assert lab.ran == SUBTASKS[:2], lab.ran
    with open(os.path.join(lab_dir, "state.pkl"), "rb") as f: saved = pickle.load(f)
    assert saved.phase_status.get("plan formulation") and not saved.phase_status.get("data preparation"), saved.phase_status
    # the YAML's real notes replace the placeholder in the lab and every agent; then the run goes on
    replaced = m.refresh_placeholder_notes(saved, [{"phases": ["data preparation"], "note": "real data note"},
                                                   {"phases": ["plan formulation"], "note": "changed plan note"}])
    assert replaced == ["data preparation"], replaced
    for holder in (saved, saved.phd, saved.ml_engineer, saved.sw_engineer):
        assert [_n["note"] for _n in holder.notes] == ["real plan note", "real data note"], holder.notes
    assert m.refresh_placeholder_notes(saved, []) == [], "a second refresh changed notes"
    saved.stop_after = "data preparation"
    assert m.run_research(saved) is True and saved.ran == SUBTASKS[:3], saved.ran
    # real main block: a resume stops while the YAML keeps the placeholder, and goes on once it has real notes
    src = os.path.join("results", "runs", "20990101-000000_phtoy", "paper0_lab1")
    base = toy_lab(src, cls=LaboratoryWorkflow, notes=[PLACEHOLDER])
    for _s in SUBTASKS[:2]: base.phase_status[_s] = True
    pickle_as_main(base, os.path.join(src, "state.pkl"))
    path = os.path.join(tmp, "phtoy.yaml")
    with open(path, "w") as f: f.write(PLACEHOLDER_YAML.format(note="PLACEHOLDER: still none"))
    proc, calls, _ = run_harness(tmp, ["--yaml-location", path, "--load-existing-path", src])
    out = proc.stdout + proc.stderr
    assert proc.returncode == 5 and "PLACEHOLDER_NOTES: 'data preparation'" in out and not calls, out[-3000:]
    with open(path, "w") as f: f.write(PLACEHOLDER_YAML.format(note="Use the toy dataset."))
    proc, calls, _ = run_harness(tmp, ["--yaml-location", path, "--load-existing-path", src, "--stop-after", "data preparation"],
                                 env_extra={"STUB_MARKS": "PLACEHOLDER|Use the toy dataset."})
    out = proc.stdout + proc.stderr
    # data preparation runs (the stub never submits code, so upstream's step limit raises: expected, not exit 5)
    assert proc.returncode not in (0, 5) and "Max tries during phase: Data Preparation" in out, out[-3000:]
    assert "Placeholder task notes replaced by the YAML's for: data preparation" in out, out[-3000:]
    assert calls and {_c["phase"] for _c in calls} == {"data preparation"}, {_c["phase"] for _c in calls}
    assert all(_c["marks"] == ["Use the toy dataset."] for _c in calls), {tuple(_c["marks"]) for _c in calls}
    # configs that use placeholders: placeholders on exactly the subtasks after plan formulation
    for cfg in sorted(glob.glob(os.path.join(REPO_ROOT, "experiment_configs", "*.yaml"))):
        notes = yaml_notes(cfg)
        if not m.placeholder_subtasks(notes): continue
        assert m.placeholder_subtasks(notes) == SUBTASKS[2:], (cfg, m.placeholder_subtasks(notes))
        for _s in SUBTASKS[:2]:
            own = [_n for _n in notes if _s in _n["phases"]]
            assert own and not any(m.is_placeholder(_n) for _n in own), (cfg, _s)


TESTS = [("stop-after", test_stop_after), ("fork", test_fork), ("score-papers", test_score_papers), ("output-cap", test_output_cap),
         ("section-search", test_section_search), ("backends", test_backends), ("short-review", test_short_review),
         ("placeholder-notes", test_placeholder_notes)]


def main():
    failed = 0
    for name, fn in TESTS:
        tmp = tempfile.mkdtemp(prefix=f"test_wr_{name}_")
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            fn(tmp)
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
        finally:
            os.chdir(cwd)
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
