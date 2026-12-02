"""
Format compliance test (plan section 3.2).

Sends each agent's real system prompt + a toy task to candidate models and checks whether the
response contains the command block the pipeline expects, using the same validators as the pipeline.
Reports, per (model, prompt case): first-try pass rate, pass rate after one format-repair call,
latency, how often <think> reasoning had to be stripped from the content, and how often an unfenced
reply (first line = command word) was accepted by wrapping it in its fence.

Usage (from the repo root):
    python scripts/format_compliance.py --models ollama:qwen3:8b --trials 5 --out results.json
"""
import os
import sys
import json
import time
import argparse
import statistics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import requests
import inference
import agents
import mlesolver
from utils import has_command, command_format
from mlesolver import MLESolver, Edit, Replace
from papersolver import PaperSolver, PaperReplace, PaperEdit
from agents import PhDStudentAgent, PostdocAgent, MLEngineerAgent, SWEngineerAgent
from toy_task import TOPIC, LIT_REVIEW, PLAN, DATASET_CODE, EXP_CODE, EXP_RESULTS, INTERPRETATION, PAPER

DEFAULT_MODELS = ["ollama:qwen3-coder:latest", "ollama:qwen3.8:27b"]


# ---------------------------------------------------------------- instrumentation
_THINK_STRIPS = [0]
_orig_strip_think = inference.strip_think


def _counting_strip_think(text):
    out = _orig_strip_think(text)
    if out != (text or "").strip(): _THINK_STRIPS[0] += 1
    return out


inference.strip_think = _counting_strip_think


def run_checked(model, system_prompt, prompt, is_valid, expected, where, temp, commands):
    t = time.time()
    _, info = inference.query_model_checked(
        model, prompt, system_prompt, is_valid=is_valid, expected=expected, where=where,
        return_info=True, temp=temp, print_cost=False, commands=commands)
    info["latency"] = time.time() - t
    return info


def run_via_pipeline(module, call):
    """Run a pipeline function (get_score) and capture its query_model_checked result."""
    captured = {}
    orig = module.query_model_checked

    def recorder(*args, **kwargs):
        kwargs["print_cost"] = False
        t = time.time()
        answer, info = orig(*args, return_info=True, **kwargs)
        info["latency"] = time.time() - t
        captured.update(info)
        return answer
    module.query_model_checked = recorder
    try: call()
    finally: module.query_model_checked = orig
    if not captured: raise RuntimeError("model call failed before returning a response")
    return captured


# ---------------------------------------------------------------- prompt cases
def agent_case(agent_cls, phase, temp=None, feedback=""):
    def run(model):
        agent = agent_cls(model=model, notes=[], max_steps=10)
        agent.lit_review_sum, agent.plan, agent.dataset_code = LIT_REVIEW, PLAN, DATASET_CODE
        agent.results_code, agent.exp_results = "\n".join(EXP_CODE), EXP_RESULTS
        sys_prompt, prompt = agent.build_prompt(TOPIC, phase, step=1, feedback=feedback)
        cmds = agent.allowed_commands(phase)
        return run_checked(model, sys_prompt, prompt, lambda r: has_command(agent.clean_text(r), cmds),
                           command_format(cmds), f"{agent_cls.__name__}/{phase}", temp, cmds)
    return run


def mle_case(step):
    def run(model):
        solver = MLESolver(dataset_code=DATASET_CODE, notes=[], insights=LIT_REVIEW, plan=PLAN, llm_str=model)
        solver.supress_print = True
        if step == "initial":
            solver.commands = [Replace()]
            prompt = "\nYou should now use ```REPLACE to create initial code to solve the challenge. Now please enter the ```REPLACE command below:\n "
        else:
            # first solve() step: empty history, as in the pipeline
            solver.commands = [Edit(), Replace()]
            solver.code_lines = list(EXP_CODE)
            prompt = solver.solve_prompt(list(EXP_CODE), EXP_RESULTS)
        return run_checked(model, solver.system_prompt(), prompt, solver.valid_command, solver.command_format(),
                           f"MLESolver/{step}", 1.0, solver.command_words())
    return run


def paper_case(step, save_loc):
    def run(model):
        solver = PaperSolver(llm_str=model, notes=[], plan=PLAN, exp_code="\n".join(EXP_CODE), exp_results=EXP_RESULTS,
                             insights=INTERPRETATION, lit_review=LIT_REVIEW, topic=TOPIC, compile_pdf=False, save_loc=save_loc)
        if step == "scaffold":
            solver.commands, solver.paper_lines = [PaperReplace(save_loc)], []
            sys_prompt = solver.system_prompt(section="scaffold")
            prompt, temp = "\nNow please enter the ```REPLACE command to create the scaffold:\n ", 0.8
        else:
            solver.commands, solver.paper_lines = [PaperEdit(save_loc)], list(PAPER)
            sys_prompt = solver.system_prompt()
            prompt, temp = "\nNow please enter a command: ", 1.0
        return run_checked(model, sys_prompt, prompt, solver.valid_command, solver.command_format(),
                           f"PaperSolver/{step}", temp, solver.command_words())
    return run


def reviewer_case(model):
    return run_via_pipeline(agents, lambda: agents.get_score(
        PLAN, "\n".join(PAPER), reward_model_llm=model,
        reviewer_type="You are a harsh but fair reviewer and expect good experiments that lead to insights for the research topic."))


def reward_case(model):
    return run_via_pipeline(mlesolver, lambda: mlesolver.get_score(
        PLAN, "\n".join(EXP_CODE), EXP_RESULTS, REWARD_MODEL_LLM=model))


def build_cases(save_loc):
    return {
        "PhD / literature review":         agent_case(PhDStudentAgent, "literature review", temp=0.4),
        "PhD / plan formulation":          agent_case(PhDStudentAgent, "plan formulation"),
        "PhD / results interpretation":    agent_case(PhDStudentAgent, "results interpretation"),
        "Postdoc / plan formulation":      agent_case(PostdocAgent, "plan formulation"),
        "Postdoc / results interpretation": agent_case(PostdocAgent, "results interpretation"),
        "MLEngineer / data preparation":   agent_case(MLEngineerAgent, "data preparation"),
        "SWEngineer / data preparation":   agent_case(SWEngineerAgent, "data preparation"),
        "MLESolver / initial REPLACE":     mle_case("initial"),
        "MLESolver / EDIT or REPLACE":     mle_case("solve"),
        "PaperSolver / scaffold REPLACE":  paper_case("scaffold", save_loc),
        "PaperSolver / EDIT":              paper_case("edit", save_loc),
        "Reviewer / review JSON":          reviewer_case,
        "MLE reward / SCORE":              reward_case,
    }


def unload(model):
    """Free VRAM before switching models."""
    if not model.startswith("ollama:"): return
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").rsplit("/v1", 1)[0]
    try: requests.post(f"{base}/api/generate", json={"model": model.split("ollama:", 1)[1], "keep_alive": 0}, timeout=60)
    except Exception as e: print(f"  (could not unload {model}: {e})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--cases", nargs="*", help="substring filter on case names")
    parser.add_argument("--out", default="format_compliance_results.json")
    parser.add_argument("--malformed-log", default="malformed_responses_compliance.jsonl")
    parser.add_argument("--no-think", action="store_true", help="disable reasoning on thinking models (sets OLLAMA_THINK=0)")
    args = parser.parse_args()
    for _m in args.models: inference.check_model_backend(_m, "--models")
    os.environ["AGENTLAB_MALFORMED_LOG"] = args.malformed_log
    if args.no_think: os.environ["OLLAMA_THINK"] = "0"
    _env_think = inference.parse_think(os.getenv("OLLAMA_THINK") or None)
    think = {True: "on", False: "off", None: "model default"}[_env_think]

    save_loc = os.path.join(os.path.dirname(os.path.abspath(args.out)), "format_compliance_tex")
    os.makedirs(os.path.join(save_loc, "tex"), exist_ok=True)
    cases = build_cases(save_loc)
    if args.cases: cases = {k: v for k, v in cases.items() if any(c.lower() in k.lower() for c in args.cases)}

    results = {"trials": args.trials, "think": think, "models": {}}
    for model in args.models:
        print(f"\n=== {model} (thinking {think}) ===", flush=True)
        results["models"][model] = {}
        for name, case in cases.items():
            trials = []
            for _t in range(args.trials):
                _THINK_STRIPS[0] = 0
                try:
                    info = case(model)
                    info["think_stripped"] = _THINK_STRIPS[0]
                except Exception as e:
                    info = {"error": f"{type(e).__name__}: {e}"}
                trials.append(info)
            ok = [t for t in trials if "error" not in t]
            summary = {
                "first_pass": sum(bool(t.get("first_valid")) for t in ok),
                "after_repair": sum(bool(t.get("final_valid")) for t in ok),
                "errors": len(trials) - len(ok),
                "think_stripped": sum(t.get("think_stripped", 0) for t in ok),
                "unfenced_accepted": sum(t.get("unfenced_accepted", 0) for t in ok),
                "median_latency_s": round(statistics.median([t["latency"] for t in ok]), 1) if ok else None,
                "trials": trials,
            }
            results["models"][model][name] = summary
            print(f"  {name:34s} first {summary['first_pass']}/{args.trials}  after repair {summary['after_repair']}/{args.trials}"
                  f"  errors {summary['errors']}  unfenced {summary['unfenced_accepted']}  median {summary['median_latency_s']}s", flush=True)
            with open(args.out, "w") as f: json.dump(results, f, indent=1)
        unload(model)

    # markdown summary: rows = prompt cases, columns = models
    models = list(results["models"])
    print("\n| Prompt case | " + " | ".join(m.replace("ollama:", "") for m in models) + " |")
    print("|---|" + "---|" * len(models))
    for name in cases:
        cells = []
        for m in models:
            s = results["models"][m][name]
            cell = f"{s['first_pass']}/{args.trials} → {s['after_repair']}/{args.trials}"
            if s["errors"]: cell += f" ({s['errors']} err)"
            cells.append(cell)
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\ncells: first-try pass → pass after one repair call; thinking {think}")
    print(f"results: {os.path.abspath(args.out)}  malformed responses: {os.path.abspath(args.malformed_log)}")


if __name__ == "__main__":
    main()
