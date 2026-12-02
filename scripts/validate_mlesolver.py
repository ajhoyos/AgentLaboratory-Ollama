"""
Validation step 3.3 (agentlab_ollama_plan.md): run the mle-solver alone on a tiny task.

Uses the running-experiments model and thinking (and reward-model, if set) from an experiment YAML, and the
breast-cancer toy task from toy_task.py. Mirrors LaboratoryWorkflow.running_experiments():
initial_solve() + (mlesolver-max-steps - 1) x solve(). Afterwards the best code is re-executed the way the solver
runs it (dataset code + code) and its printed numbers are compared with the output the solver stored.

Writes to --out-dir: summary.json, calls.jsonl, malformed.jsonl, run_experiments.py, experiment_output.log,
rerun_output.log, and any figures the code saves.

Usage (from the repo root):
    python scripts/validate_mlesolver.py --config experiment_configs/MATH_ollama_minimal.yaml --out-dir results/validation/run1
"""
import os
import re
import sys
import json
import time
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import inference
import mlesolver
from tools import execute_code
from mlesolver import MLESolver
from ai_lab_repo import parse_yaml, resolve_phase_config, resolve_override, validate_ollama_models, configure_experiment_model
from toy_task import LIT_REVIEW, PLAN, DATASET_CODE

NUMBER = re.compile(r"-?\d+\.\d+")
LINE_NUMBER_ARTIFACT = re.compile(r"^(\d+ \||\s*\d+\s+\d+\s*$)", re.MULTILINE)


def read_calls(path):
    return [json.loads(_l) for _l in open(path)] if os.path.exists(path) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "experiment_configs", "MATH_ollama_minimal.yaml"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, help="mle-solver steps (default: mlesolver-max-steps from the config)")
    args = parser.parse_args()

    config_path = os.path.abspath(args.config)
    cfg = parse_yaml(config_path)
    models, thinks = resolve_phase_config(cfg.llm_backend, cfg.phase_backends, cfg.think)
    model, think = models["running experiments"], thinks["running experiments"]
    reward = resolve_override(cfg.reward_model, "reward-model")
    validate_ollama_models([("phase-backends.running experiments", model, think)]
                           + ([("reward-model", reward[0], inference.parse_think(reward[1]))] if reward else []))
    configure_experiment_model(models, thinks)
    steps = args.steps or int(cfg.mlesolver_max_steps)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    call_log, malformed_log = os.path.join(out_dir, "calls.jsonl"), os.path.join(out_dir, "malformed.jsonl")
    os.environ["AGENTLAB_CALL_LOG"], os.environ["AGENTLAB_MALFORMED_LOG"] = call_log, malformed_log
    os.environ["AGENTLAB_PHASE"] = "running experiments"
    inference.set_thread_phase("running experiments")
    inference.set_thread_think(think)
    # generated code writes figures to the working directory
    os.chdir(out_dir)

    code_repairs = []
    orig_repair = mlesolver.code_repair
    def counting_repair(*a, **kw):
        code_repairs.append(kw.get("ctype"))
        return orig_repair(*a, **kw)
    mlesolver.code_repair = counting_repair

    # command outcomes, failed edit executions, and executed code containing line-number artifacts
    outcomes = {"edit ok": 0, "edit failed": 0, "replace ok": 0, "replace failed": 0}
    edit_exec_failures, artifact_execs = [0], [0]
    orig_process = MLESolver.process_command
    def counting_process(self, model_resp):
        ret = orig_process(self, model_resp)
        cmd_str = str(ret[0])
        if "Code editing FAILED" in cmd_str: outcomes["edit failed"] += 1
        elif "successfully edited" in cmd_str: outcomes["edit ok"] += 1
        elif "successfully replaced" in cmd_str: outcomes["replace ok"] += 1
        elif "Code replacement FAILED" in cmd_str: outcomes["replace failed"] += 1
        return ret
    MLESolver.process_command = counting_process
    orig_edit_exec = mlesolver.Edit.execute_command
    def counting_edit_exec(self, *a):
        ret = orig_edit_exec(self, *a)
        if not ret[0]: edit_exec_failures[0] += 1
        return ret
    mlesolver.Edit.execute_command = counting_edit_exec
    orig_execute = mlesolver.execute_code
    def checking_execute(code_str, *a, **kw):
        # skip the dataset-code prefix; only the generated code can carry artifacts
        if LINE_NUMBER_ARTIFACT.search(code_str[len(DATASET_CODE):] if code_str.startswith(DATASET_CODE) else code_str): artifact_execs[0] += 1
        return orig_execute(code_str, *a, **kw)
    mlesolver.execute_code = checking_execute

    print(f"mle-solver on {model} (thinking {think}), reward {reward[0] if reward else model}, {steps} steps", flush=True)
    solver = MLESolver(dataset_code=DATASET_CODE, notes="", insights=LIT_REVIEW, max_steps=steps, plan=PLAN, llm_str=model,
                       **({"reward_llm": reward[0], "reward_think": reward[1]} if reward else {}))

    records, t_all = [], time.time()
    def run_step(name, fn):
        n_calls, n_repairs, t = len(read_calls(call_log)), len(code_repairs), time.time()
        ret = fn()
        calls = read_calls(call_log)[n_calls:]
        rec = {"step": name, "seconds": round(time.time() - t, 1),
               "calls": sum(_c["ok"] for _c in calls), "failed_attempts": sum(not _c["ok"] for _c in calls),
               "format_repairs": sum(_c.get("stage") == "repair" for _c in calls),
               "code_repairs": len(code_repairs) - n_repairs, "best_score": solver.best_codes[0][1]}
        if isinstance(ret, tuple): rec["command"] = str(ret[1])[:300]
        records.append(rec)
        print(f"{name}: {rec}", flush=True)
    run_step("initial_solve", solver.initial_solve)
    for _i in range(steps - 1): run_step(f"solve {_i + 1}", solver.solve)

    code, score, output = "\n".join(solver.best_codes[0][0]), solver.best_codes[0][1], str(solver.best_codes[0][2])
    with open(os.path.join(out_dir, "run_experiments.py"), "w") as f: f.write(code)
    with open(os.path.join(out_dir, "experiment_output.log"), "w") as f: f.write(output)
    # re-execute the best code exactly as the solver does and compare the numbers it prints
    rerun = execute_code(f"{DATASET_CODE}\n{code}")
    with open(os.path.join(out_dir, "rerun_output.log"), "w") as f: f.write(rerun)
    stored_nums, rerun_nums = NUMBER.findall(output), NUMBER.findall(rerun)

    calls = read_calls(call_log)
    summary = {
        "config": os.path.relpath(config_path, REPO_ROOT),
        "model": model, "think": think, "reward_model": reward[0] if reward else model,
        "steps": records, "steps_completed": len(records), "total_seconds": round(time.time() - t_all, 1),
        "final_reward_score": score,
        "calls": sum(_c["ok"] for _c in calls), "failed_attempts": sum(not _c["ok"] for _c in calls),
        "tokens_in": sum(_c.get("tokens_in") or 0 for _c in calls), "tokens_out": sum(_c.get("tokens_out") or 0 for _c in calls),
        "malformed_responses": len(read_calls(malformed_log)), "code_repairs": code_repairs,
        "command_outcomes": outcomes, "edit_execution_failures": edit_exec_failures[0],
        "executions_with_line_number_artifacts": artifact_execs[0],
        "rerun_ok": "[CODE EXECUTION ERROR]" not in rerun,
        "rerun_numbers_match": stored_nums == rerun_nums,
        "stored_numbers": stored_nums, "rerun_numbers": rerun_nums,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f: json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
