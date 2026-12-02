"""
Score final papers with several models as reviewers, and measure self-preference (experiment_plans/writer_reviewer.md).

Each paper (a lab folder's report.txt, with the plan from its state.pkl) gets the three-persona ReviewersAgent review
from every scorer model (thinking on by default). A paper's score is the mean of the valid composite reviewer-form
scores (0-10, the score the pipeline uses everywhere); the mean "Overall" rating (1-10) is shown beside it.

Reviews already made are not repeated:
- the variant's own report-refinement reviews (refinement_reviews.jsonl) are reused for a scorer when the model and
  thinking match and the sha256 of the report and the plan match (--rescore-all turns this off);
- fresh reviews are cached per (model, think, persona, plan sha256, report sha256) in results/cache/score_papers/,
  so a rerun makes no model calls.

Calls are grouped by scorer (one model swap); the model Ollama already has loaded goes first.

Self-preference, with S_m(w) = mean score scorer m gives the papers written by w:
  delta_m = S_m(own papers) - S_m(the other writers' papers); with two writers, delta_q + delta_g cancels any real
  quality difference between them.

"In-loop best (max over attempts)" is the paper-solver's own score of the paper it kept: the maximum over its attempts
of the in-loop reward model's score (the writer itself, thinking off, unless reward-model is set). It is biased upward
by the selection and is not comparable across scorers, nor with the post-hoc scores here.

Output: <out-prefix>.csv (one row per paper, scorer and persona), .md (tables, also printed) and .json, plus the
model-call log <out-prefix>_calls.jsonl and malformed replies <out-prefix>_malformed.jsonl (never the repo root).
This runs the scorer models on the GPU unless every review is reused or cached; do not overlap it with other GPU work.

Usage (from the repo root):
    python scripts/score_papers.py results/runs/*_wr_qwen_r[123] results/runs/*_wr_gemma_r[123] \
        [--models ollama:qwen3.8:27b ollama:gemma4:31b] [--think on] [--rescore-all] [--out-prefix results/eval/...]
"""
import os
import re
import sys
import csv
import glob
import json
import time
import pickle
import hashlib
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import requests
import inference
from inference import parse_think, ollama_api_base, check_model_backend
from agents import get_score, extract_json_between_markers, REVIEWER_PERSONAS

DEFAULT_MODELS = ["ollama:qwen3.8:27b", "ollama:gemma4:31b"]
sha = lambda _t: hashlib.sha256((_t or "").encode()).hexdigest()
short = lambda _m: _m.replace("ollama:", "")


def read_jsonl(path):
    if not os.path.exists(path): return []
    with open(path) as f: return [json.loads(_l) for _l in f if _l.strip()]


def load_state(path):
    """A pickled LaboratoryWorkflow (saved from ai_lab_repo.py run as __main__)."""
    import __main__, ai_lab_repo
    __main__.LaboratoryWorkflow = ai_lab_repo.LaboratoryWorkflow
    with open(path, "rb") as f: return pickle.load(f)


def find_labs(paths):
    """Lab folders (holding report.txt and state.pkl) given as lab folders or run folders."""
    labs = []
    for _p in paths:
        cands = [_p] if os.path.exists(os.path.join(_p, "state.pkl")) else sorted(glob.glob(os.path.join(_p, "paper*_lab*")))
        found = [_c for _c in cands if os.path.isfile(os.path.join(_c, "report.txt")) and os.path.isfile(os.path.join(_c, "state.pkl"))]
        if not found: print(f"WARNING: no finished paper (report.txt + state.pkl) in {_p}")
        labs += found
    return list(dict.fromkeys(os.path.normpath(_l) for _l in labs))


def paper_info(lab_dir):
    state = load_state(os.path.join(lab_dir, "state.pkl"))
    with open(os.path.join(lab_dir, "report.txt")) as f: report = f.read()
    fork = {}
    if os.path.exists(os.path.join(lab_dir, "fork.json")):
        with open(os.path.join(lab_dir, "fork.json")) as f: fork = json.load(f)
    run_dir = os.path.dirname(lab_dir)
    in_loop = None
    if os.path.exists(os.path.join(run_dir, "run.log")):
        with open(os.path.join(run_dir, "run.log"), errors="replace") as f:
            found = re.findall(r"Report writing completed, reward function score: ([-\d.]+)", f.read())
        if found: in_loop = float(found[-1])
    refinement = read_jsonl(os.path.join(lab_dir, "refinement_reviews.jsonl"))
    return {"lab": lab_dir, "run": os.path.basename(run_dir), "variant": fork.get("variant") or os.path.basename(run_dir),
            "writer": state.phase_models.get("report writing"), "plan": state.phd.plan, "report": report,
            "in_loop": in_loop, "refinement": refinement[-1] if refinement else None, "source_unchanged": fork.get("source_unchanged")}


def overall_of(text):
    try: return int(extract_json_between_markers(text or "")["Overall"])
    except Exception: return None


def loaded_models():
    """Models Ollama has in memory now (empty if it cannot be asked)."""
    try:
        resp = requests.get(f"{ollama_api_base()}/api/ps", timeout=10)
        return {"ollama:" + (_m.get("name") or _m.get("model")) for _m in resp.json().get("models", [])}
    except Exception: return set()


def review(paper, model, think, persona_idx, cache_dir, rescore_all):
    """(score, overall, valid, source) for one persona's review of one paper by one model."""
    persona = REVIEWER_PERSONAS[persona_idx]
    ref = paper["refinement"]
    if (not rescore_all and ref and ref.get("model") == model and ref.get("think") == think
            and ref.get("report_sha256") == sha(paper["report"]) and ref.get("plan_sha256") == sha(paper["plan"])):
        match = [_r for _r in ref.get("reviews", []) if _r.get("persona") == persona]
        if match and match[0].get("valid"):
            return match[0]["score"], overall_of(match[0].get("text")), True, "refinement"
    key = sha(f"{model}|{think}|{persona}|{sha(paper['plan'])}|{sha(paper['report'])}")[:24]
    path = os.path.join(cache_dir, key + ".json")
    if os.path.exists(path):
        with open(path) as f: c = json.load(f)
        return c["score"], c["overall"], c["valid"], "cache"
    result = get_score(outlined_plan=paper["plan"], latex=paper["report"], reward_model_llm=model, reviewer_type=persona, think=think)
    # get_score returns (score, text, valid); its unreachable fallback returns (0, error)
    score, text, valid = (tuple(result) + (False,))[:3]
    valid = bool(valid) and score is not None
    c = {"model": model, "think": think, "persona": persona, "lab": paper["lab"], "score": score if valid else None,
         "overall": overall_of(text) if valid else None, "valid": valid, "text": text if isinstance(text, str) else str(text)}
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w") as f: json.dump(c, f)
    return c["score"], c["overall"], valid, "fresh"


def mean(values):
    values = [_v for _v in values if _v is not None]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="run folders or lab folders")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--think", default="on")
    parser.add_argument("--rescore-all", action="store_true", help="do not reuse refinement reviews (cached fresh reviews are still used)")
    parser.add_argument("--cache-dir", default=os.path.join(REPO_ROOT, "results", "cache", "score_papers"))
    parser.add_argument("--out-prefix", default=os.path.join(REPO_ROOT, "results", "eval", f"writer_reviewer_{time.strftime('%Y%m%d-%H%M%S')}"))
    args = parser.parse_args()
    for _m in args.models: check_model_backend(_m, "--models")
    think = parse_think(args.think)
    # this run's call and malformed-response logs go next to its output, not into the working directory
    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    os.environ["AGENTLAB_CALL_LOG"] = args.out_prefix + "_calls.jsonl"
    os.environ["AGENTLAB_MALFORMED_LOG"] = args.out_prefix + "_malformed.jsonl"
    papers = [paper_info(_l) for _l in find_labs(args.paths)]
    if not papers: sys.exit("no papers to score")
    loaded = loaded_models()
    scorers = sorted(args.models, key=lambda _m: (_m not in loaded, args.models.index(_m)))
    inference.set_thread_phase("score papers")

    rows = []
    for model in scorers:
        print(f"Scoring {len(papers)} papers with {model} (think {args.think})", flush=True)
        for p in papers:
            for i in range(len(REVIEWER_PERSONAS)):
                score, overall, valid, source = review(p, model, think, i, args.cache_dir, args.rescore_all)
                rows.append({"variant": p["variant"], "run": p["run"], "writer": p["writer"], "scorer": model, "persona": i + 1,
                             "source": source, "score": score, "overall": overall, "valid": valid})
                print(f"  {p['run']} | writer {short(p['writer'] or '?')} | persona {i + 1}: {score} ({source})", flush=True)

    per = {}
    for r in rows:
        per.setdefault((r["run"], r["scorer"]), []).append(r)
    cell = lambda run, m, k: mean([_r[k] for _r in per.get((run, m), []) if _r["valid"]])
    fmt = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
    lines = [f"# Writer experiment: cross-scoring ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Scorers: {', '.join(scorers)} (think {args.think}); score = mean of the 3 reviewer personas' composite score (0-10); "
             "Overall = mean Overall rating (1-10).", ""]
    head = ["Run", "Variant", "Writer", "In-loop best (max over attempts)"] + [f"Score by {short(_m)}" for _m in scorers] + [f"Overall by {short(_m)}" for _m in scorers] + ["Reused / cached / fresh", "Source unchanged"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for p in papers:
        src = [_r["source"] for _m in scorers for _r in per.get((p["run"], _m), [])]
        lines.append("| " + " | ".join([p["run"], p["variant"], short(p["writer"] or "?"), fmt(p["in_loop"])]
                                       + [fmt(cell(p["run"], _m, "score")) for _m in scorers] + [fmt(cell(p["run"], _m, "overall")) for _m in scorers]
                                       + [f"{src.count('refinement')} / {src.count('cache')} / {src.count('fresh')}", str(p["source_unchanged"])]) + " |")

    lines += ["", "In-loop best (max over attempts): the highest score the paper-solver's own reward model (the writer, thinking "
                  "off) gave over its attempts. It is biased upward by the selection and not comparable across scorers or with "
                  "the post-hoc scores."]
    writers = sorted({p["writer"] for p in papers if p["writer"]}, key=lambda _w: (_w not in scorers, scorers.index(_w) if _w in scorers else 0, _w))
    S = {}
    for k in ("score", "overall"):
        for w in writers:
            for m in scorers:
                S[(k, w, m)] = mean([cell(p["run"], m, k) for p in papers if p["writer"] == w])
    for k, label in (("score", "Composite score"), ("overall", "Overall rating")):
        lines += ["", f"{label}: mean over each writer's papers (rows writer, columns scorer)", "",
                  "| Writer | Papers | " + " | ".join(short(_m) for _m in scorers) + " |", "|---|---|" + "---|" * len(scorers)]
        for w in writers:
            lines.append(f"| {short(w)} | {sum(p['writer'] == w for p in papers)} | " + " | ".join(fmt(S[(k, w, _m)]) for _m in scorers) + " |")

    deltas = {}
    for k in ("score", "overall"):
        for m in scorers:
            if m not in writers: continue
            others = [S[(k, _w, m)] for _w in writers if _w != m]
            if S[(k, m, m)] is None or mean(others) is None: continue
            deltas[f"{k}|{m}"] = S[(k, m, m)] - mean(others)
    lines += ["", "Self-preference: delta_m = S_m(own papers) - S_m(other writers' papers)", "",
              "| Scorer | delta (composite) | delta (Overall) |", "|---|---|---|"]
    for m in scorers:
        if f"score|{m}" in deltas or f"overall|{m}" in deltas:
            lines.append(f"| {short(m)} | {fmt(deltas.get(f'score|{m}'))} | {fmt(deltas.get(f'overall|{m}'))} |")
    both = [m for m in scorers if f"score|{m}" in deltas]
    if len(both) == 2 and len(writers) == 2:
        for k in ("score", "overall"):
            deltas[f"{k}|sum"] = sum(deltas[f"{k}|{m}"] for m in both)
        lines.append(f"| sum (quality difference cancels) | {fmt(deltas['score|sum'])} | {fmt(deltas['overall|sum'])} |")
    invalid = sum(not _r["valid"] for _r in rows)
    lines += ["", f"Reviews: {len(rows)} ({sum(_r['source'] == 'refinement' for _r in rows)} reused from refinement, "
                  f"{sum(_r['source'] == 'cache' for _r in rows)} cached, {sum(_r['source'] == 'fresh' for _r in rows)} fresh); "
                  f"{invalid} without a valid score (left out of the means).",
              "n is small (one base state, a few repeats per writer): descriptive only."]
    if any(p["source_unchanged"] is False for p in papers): lines.append("WARNING: a fork reports that it modified its source run.")

    report = "\n".join(lines) + "\n"
    print("\n" + report)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    with open(args.out_prefix + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with open(args.out_prefix + ".md", "w") as f: f.write(report)
    with open(args.out_prefix + ".json", "w") as f:
        json.dump({"scorers": scorers, "think": think, "papers": [{k: p[k] for k in ("run", "variant", "writer", "in_loop", "source_unchanged")} for p in papers],
                   "means": {f"{k}|{w}|{m}": v for (k, w, m), v in S.items()}, "deltas": deltas,
                   "sources": {s: sum(_r["source"] == s for _r in rows) for s in ("refinement", "cache", "fresh")}}, f, indent=2)
    print(f"Written to {args.out_prefix}.md / .csv / .json (calls: {args.out_prefix}_calls.jsonl, "
          f"malformed replies: {args.out_prefix}_malformed.jsonl)")


if __name__ == "__main__":
    main()
