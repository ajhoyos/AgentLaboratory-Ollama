"""
Score the papers literature reviews added, with an independent judge, and compare conditions.

Takes run folders from run_lit_review.py (one condition each, labs r1, r2, ...) and/or full pipeline runs (their
state.pkl), e.g. the validated runs as a baseline. Each added paper is scored against the run's research topic by the
judge model (default: eval-judge in experiment_configs/MATH_ollama_minimal.yaml, gemma4:31b with thinking; without it
qwen3.8:27b with thinking; never the relevance-gate model): 0 unrelated, 1 related (useful
background), 2 directly useful (informs the method, baselines or evaluation). Scores are cached in
results/cache/eval_lit/, so re-running costs nothing.

Per condition (mean over its labs): papers added, completed reviews, precision (score >= 1 / added), directly useful
(score 2 / added), full-text rate (text not abstract-only), review wall time, ADD_PAPER rejections, malformed replies
and paper-source retries. A CSV of every paper and score, with an empty human_score column for spot checks, is
written to results/eval/.

This runs the judge model on the GPU; do not overlap it with other GPU work.

Usage (from the repo root):
    python scripts/eval_lit_review.py results/runs/<..._litreview_multi-gateon> results/runs/<baseline run> ...
        [--config experiment_configs/MATH_ollama_minimal.yaml] [--model ollama:<tag>] [--think on|off]
"""
import os
import re
import sys
import csv
import json
import time
import pickle
import hashlib
import argparse
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from inference import query_model_checked, set_thread_think, parse_think, SCORING_MAX_TOKENS, check_model_backend

CACHE_DIR = os.path.join("results", "cache", "eval_lit")
DEFAULT_CONFIG = os.path.join("experiment_configs", "MATH_ollama_minimal.yaml")
FALLBACK_JUDGE = ("ollama:qwen3.8:27b", "on")


def config_judge(path):
    """(model, think) from the config's eval-judge entry ("ollama:<tag>" or {model, think}), or None."""
    import yaml
    if not path or not os.path.exists(path): return None
    with open(path) as f: entry = (yaml.safe_load(f) or {}).get("eval-judge")
    if not entry: return None
    if isinstance(entry, str): return entry, "default"
    if isinstance(entry, dict) and isinstance(entry.get("model"), str):
        think = entry.get("think", "default")
        return entry["model"], {True: "on", False: "off"}.get(think, think)
    raise ValueError(f"{path}: eval-judge must be a model string or {{model: ..., think: on|off}}, got {entry!r}")
SYSTEM = "You are an expert reviewer judging how relevant a paper is to a research project."


def read_jsonl(path):
    if not os.path.exists(path): return []
    with open(path) as f: return [json.loads(_l) for _l in f if _l.strip()]


def load_state(path):
    """A pickled LaboratoryWorkflow (saved from ai_lab_repo.py run as __main__)."""
    import __main__, ai_lab_repo
    __main__.LaboratoryWorkflow = ai_lab_repo.LaboratoryWorkflow
    with open(path, "rb") as f: return pickle.load(f)


def labs_of(run_dir):
    """[(lab folder, papers, topic, completed, seconds)] for a run_lit_review.py folder or a pipeline run folder."""
    labs, condition = [], {}
    if os.path.exists(os.path.join(run_dir, "condition.json")):
        with open(os.path.join(run_dir, "condition.json")) as f: condition = json.load(f)
    for name in sorted(os.listdir(run_dir)):
        lab = os.path.join(run_dir, name)
        if os.path.exists(os.path.join(lab, "lit_review.json")):
            with open(os.path.join(lab, "lit_review.json")) as f: result = json.load(f)
            labs.append((lab, result["papers"], condition.get("topic"), result["completed"], result["seconds"]))
        elif os.path.exists(os.path.join(lab, "state.pkl")):
            state = load_state(os.path.join(lab, "state.pkl"))
            phases = [_p for _p in read_jsonl(os.path.join(lab, "phase_log.jsonl")) if _p["subtask"] == "literature review"]
            papers = [{**_p, "text_start": (_p.get("full_text") or "")[:4000]} for _p in state.phd.lit_review]
            labs.append((lab, papers, state.research_topic, state.phase_status.get("literature review", False),
                         sum(_p["seconds"] for _p in phases) or None))
    label = (f"{condition['sources']} / gate {'on' if condition['gate'] else 'off'}" if condition
             else f"pipeline {os.path.basename(os.path.normpath(run_dir))}")
    return label, labs


def judge(paper, topic, model, think):
    """(score 0-2 or None, reason), cached per model, topic and paper."""
    key = hashlib.sha256(f"{model}|{think}|{topic}|{paper['arxiv_id']}".encode()).hexdigest()[:24]
    path = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(path):
        with open(path) as f: cached = json.load(f)
        return cached["score"], cached["reason"]
    prompt = (f"Research project:\n{topic}\n\nPaper {paper['arxiv_id']}" + (f": {paper['title']}" if paper.get("title") else "")
              + f"\n{paper['text_start'][:4000]}\n\n"
              "How relevant is this paper to the research project?\n"
              "0 = unrelated (a different problem or domain)\n"
              "1 = related (useful background for the project)\n"
              "2 = directly useful (informs the method, baselines or evaluation of this project)\n"
              "Answer with 'SCORE: <0, 1 or 2>' on the first line and a one-sentence reason on the second line.")
    pattern = re.compile(r"SCORE:\s*([012])\b", re.I)
    set_thread_think(think)
    answer = query_model_checked(model_str=model, prompt=prompt, system_prompt=SYSTEM, temp=0.0, where="eval_lit_review", max_tokens=SCORING_MAX_TOKENS,
                                 is_valid=lambda _r: bool(pattern.search(_r)), expected="SCORE: <0, 1 or 2>\n<one-sentence reason>")
    m = pattern.search(answer)
    score = int(m.group(1)) if m else None
    reason = " ".join(answer[m.end():].split())[:300] if m else answer.strip()[:300]
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f: json.dump({"paper": paper["arxiv_id"], "topic": topic, "model": model, "score": score, "reason": reason}, f)
    return score, reason


def lab_metrics(lab, papers, scores, completed, seconds):
    events = read_jsonl(os.path.join(lab, "lit_review.jsonl"))
    adds = [_e for _e in events if _e["event"] == "add_paper"]
    malformed = [_m for _m in read_jsonl(os.path.join(lab, "malformed_responses.jsonl")) if _m.get("phase") == "literature review"]
    waits = [_e for _e in read_jsonl(os.path.join(lab, "sources.jsonl")) + read_jsonl(os.path.join(lab, "arxiv.jsonl"))
             if _e["event"] == "wait" and _e.get("phase") == "literature review"]
    judged = [_s for _s in scores if _s is not None]
    full = [_p for _p in papers if (_p.get("source") or "arXiv") != "abstract only"]
    ratio = lambda _n, _d: _n / _d if _d else None
    return {"added": len(papers), "completed": bool(completed), "precision": ratio(sum(_s >= 1 for _s in judged), len(judged)),
            "directly_useful": ratio(sum(_s == 2 for _s in judged), len(judged)), "full_text_rate": ratio(len(full), len(papers)),
            "seconds": seconds, "add_attempts": len(adds) or None,
            "rejected": sum(_e.get("decision") == "rejected" for _e in adds) if adds else None,
            "summary_calls": sum(_e["event"] == "summary" for _e in events) or None,
            "full_text_calls": sum(_e["event"] == "full_text" for _e in events) or None,
            "malformed": len(malformed), "source_retries": len(waits), "unjudged": len(scores) - len(judged)}


def mean(values):
    values = [_v for _v in values if _v is not None]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML whose eval-judge sets the default judge")
    parser.add_argument("--model", default=None, help="judge model (overrides the config)")
    parser.add_argument("--think", default=None, help="on, off or default (overrides the config)")
    args = parser.parse_args()
    judge_model, judge_think = config_judge(args.config) or FALLBACK_JUDGE
    args.model = args.model or judge_model
    args.think = args.think or judge_think
    check_model_backend(args.model, "--model")
    think = parse_think(args.think)
    rows, by_condition = [], defaultdict(list)
    for run_dir in args.run_dirs:
        label, labs = labs_of(run_dir)
        if not labs: print(f"WARNING: no literature reviews found in {run_dir}")
        for lab, papers, topic, completed, seconds in labs:
            scores = []
            for p in papers:
                score, reason = judge(p, topic, args.model, think)
                scores.append(score)
                rows.append({"condition": label, "lab": lab, "id": p["arxiv_id"], "title": p.get("title") or "",
                             "source": p.get("source") or "arXiv", "score": score, "reason": reason, "human_score": ""})
                print(f"{label} | {os.path.basename(lab)} | {p['arxiv_id']}: {score} {reason[:100]}", flush=True)
            by_condition[label].append(lab_metrics(lab, papers, scores, completed, seconds))

    os.makedirs(os.path.join("results", "eval"), exist_ok=True)
    csv_path = os.path.join("results", "eval", f"lit_review_{time.strftime('%Y%m%d-%H%M%S')}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["condition"])
        writer.writeheader(); writer.writerows(rows)

    fmt = lambda _v, _p=False: "-" if _v is None else (f"{_v:.0%}" if _p else f"{_v:.1f}")
    print(f"\nJudge: {args.model} (think {args.think}); 1 = related, 2 = directly useful; means over each condition's reviews\n")
    print("| Condition | Reviews | Completed | Papers added | Precision (>=1) | Directly useful (2) | Full text | Wall time | "
          "Rejected / attempts | SUMMARY | FULL_TEXT | Malformed | Source retries |")
    print("|" + "---|" * 13)
    for label, labs in by_condition.items():
        m = lambda _k: mean([_l[_k] for _l in labs])
        print(f"| {label} | {len(labs)} | {sum(_l['completed'] for _l in labs)}/{len(labs)} | {fmt(m('added'))} "
              f"| {fmt(m('precision'), True)} | {fmt(m('directly_useful'), True)} | {fmt(m('full_text_rate'), True)} "
              f"| {fmt(m('seconds'))} s | {fmt(m('rejected'))} / {fmt(m('add_attempts'))} | {fmt(m('summary_calls'))} "
              f"| {fmt(m('full_text_calls'))} | {fmt(m('malformed'))} | {fmt(m('source_retries'))} |")
    unjudged = sum(_l["unjudged"] for _labs in by_condition.values() for _l in _labs)
    if unjudged: print(f"\n{unjudged} papers got no valid score from the judge (left out of precision).")
    print(f"\nPer-paper scores: {csv_path} (fill human_score for a spot check of the judge)")


if __name__ == "__main__":
    main()
