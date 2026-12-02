"""
Run only the literature-review phase, for A/B comparisons of paper sources and the relevance gate.

Each invocation is one condition, repeated --repeats times: results/runs/<timestamp>_litreview_<sources>-gate<on|off>/
holds run.log, condition.json and one lab folder per repeat (r1, r2, ...) with the usual calls.jsonl, phase_log.jsonl,
malformed_responses.jsonl, sources.jsonl and lit_review.jsonl, plus lit_review.json (the papers added). Models,
thinking, topic and task notes come from the YAML; summarize_run.py and eval_lit_review.py read the folder.

This runs the literature-review model on the GPU (a few minutes per repeat); do not overlap it with other GPU work.

Usage (from the repo root):
    python scripts/run_lit_review.py --sources multi --gate on [--papers 5] [--repeats 3] [--max-steps 40]
    python scripts/run_lit_review.py --sources arxiv --gate off        # the original literature review
"""
import os
import sys
import json
import time
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import ai_lab_repo
from ai_lab_repo import (LaboratoryWorkflow, SUBTASKS, RUNS_DIR, parse_yaml, resolve_phase_config, validate_ollama_models,
                         _Tee)
from inference import set_thread_phase
from tools import reset_sources

SUBTASK = "literature review"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yaml-location", default="experiment_configs/MATH_ollama_minimal.yaml")
    parser.add_argument("--sources", choices=["multi", "arxiv"], required=True)
    parser.add_argument("--gate", choices=["on", "off"], required=True)
    parser.add_argument("--papers", type=int, default=5, help="papers the review must add (num-papers-lit-review)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=40, help="agent turns before the review gives up")
    args = parser.parse_args()

    cfg = parse_yaml(args.yaml_location)
    models, thinks = resolve_phase_config(cfg.llm_backend, cfg.phase_backends, cfg.think)
    model, think = models[SUBTASK], thinks[SUBTASK]
    validate_ollama_models([(f"phase-backends.{SUBTASK}", model, think)])
    notes = [{"phases": [_task.replace("-", " ")], "note": _note} for _task in cfg.task_notes for _note in cfg.task_notes[_task]]
    condition = {"sources": args.sources, "gate": args.gate == "on", "papers": args.papers, "max_steps": args.max_steps,
                 "model": model, "think": think, "config": args.yaml_location, "topic": cfg.research_topic}

    run_root = os.path.join(RUNS_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_litreview_{args.sources}-gate{args.gate}")
    os.makedirs(run_root)
    with open(os.path.join(run_root, "condition.json"), "w") as f: json.dump(condition, f, indent=1)
    log = open(os.path.join(run_root, "run.log"), "a", buffering=1)
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
    print(f"Run folder: {run_root}\nCondition: {json.dumps(condition)}")

    for _r in range(1, args.repeats + 1):
        lab_dir = os.path.join(run_root, f"r{_r}")
        os.makedirs(lab_dir)
        # a source that gave up in an earlier repeat is reachable again: repeats are independent samples
        reset_sources()
        for _env, _file in (("AGENTLAB_CALL_LOG", "calls.jsonl"), ("AGENTLAB_MALFORMED_LOG", "malformed_responses.jsonl"),
                            ("AGENTLAB_SOURCES_LOG", "sources.jsonl"), ("AGENTLAB_LIT_LOG", "lit_review.jsonl")):
            os.environ[_env] = os.path.join(lab_dir, _file)
        lab = LaboratoryWorkflow(research_topic=cfg.research_topic, openai_api_key=None, notes=notes,
                                 agent_model_backbone=models, phase_think=thinks, num_papers_lit_review=args.papers,
                                 human_in_loop_flag={_s: False for _s in SUBTASKS}, lab_dir=lab_dir,
                                 lit_review_sources=args.sources, local_library=cfg.local_library,
                                 relevance_gate=args.gate == "on")
        lab.max_steps = args.max_steps
        print(f"\n{'#' * 30} repeat {_r}/{args.repeats}: {lab_dir}")
        lab.set_model(model, think)
        set_thread_phase(SUBTASK)
        os.environ["AGENTLAB_PHASE"] = SUBTASK
        start = time.time()
        lab.literature_review()
        lab.log_subtask_time(SUBTASK, start)
        papers = [{_k: _v for _k, _v in _p.items() if _k != "full_text"} | {"text_start": (_p.get("full_text") or "")[:4000]}
                  for _p in lab.phd.lit_review]
        # the review stops early (completed False) when max-steps runs out before enough papers were added
        result = {"completed": len(papers) >= args.papers, "seconds": round(time.time() - start, 1), "papers": papers}
        with open(os.path.join(lab_dir, "lit_review.json"), "w") as f: json.dump(result, f, indent=1)
        print(f"repeat {_r}: {len(papers)} papers added in {result['seconds']:.0f} s" + ("" if result["completed"] else " (incomplete)"))
    print(f"\nDone. Summaries: python scripts/summarize_run.py --run-dir {run_root} --no-save; "
          f"relevance: python scripts/eval_lit_review.py {run_root}")


if __name__ == "__main__":
    main()
