"""
Summarize an Agent Laboratory run per subtask: model, thinking setting, calls, time, tokens, format repairs and
malformed responses, plus an estimated Anthropic API cost for the same token counts.

--run-dir is a run folder from ai_lab_repo.py (results/runs/<timestamp>_<config>/, default: the newest one), one of
its paper/lab subfolders, or a validate_mlesolver.py --out-dir. Each lab folder with logs is summarized from:
  calls.jsonl                  one record per model call attempt (written when AGENTLAB_CALL_LOG is set)
  phase_log.jsonl              wall time and copilot wait (human_wait_seconds) per subtask (written by ai_lab_repo.py)
  malformed_responses.jsonl    replies that failed the format check (or malformed.jsonl)
  lit_review.jsonl             literature-review SUMMARY / FULL_TEXT events and every ADD_PAPER decision (relevance gate)
  sources.jsonl                arXiv / Semantic Scholar / Unpaywall / PDF-host backoff waits, give-ups, skips and search errors
                               (tools.py, AGENTLAB_SOURCES_LOG; arxiv.jsonl in older runs); runs logged before either
                               existed fall back to the "arXiv HTTP ... waiting N s" lines in --log
--log is the run's stdout log (default: <run folder>/run.log), for the count of "Inference Exception" lines and the
scores: the experiment score (mle-solver reward, 0-1), the in-loop best paper score (the reward model's reviewer-form
score of the report the paper-solver kept, i.e. the maximum over its attempts; not comparable across scorers, 0-10) and
the report-refinement reviews (0-10).

Human wait is the time copilot mode spent waiting at input() prompts; it is shown separately and left out of wall time.
Runs logged before human_wait_seconds existed get an estimate when their config.yaml has copilot-mode on: the largest
gap in each subtask with no model call in flight, marked "~".

The summary is printed and saved in the --run-dir folder as summary.md and summary.json (the only files of a run
folder that git tracks); --no-save skips that.

Usage (from the repo root):
    python scripts/summarize_run.py                       # newest run in results/runs/
    python scripts/summarize_run.py --run-dir results/runs/<run> [--log run.log] [--json other.json] [--no-save]

Token counts come from the local model's tokenizer; Claude's tokenizer counts differ, so treat costs as +/-20%.
Experiment-code calls (query_local) are listed separately and excluded from the API cost: they stay local.
"""
import os
import re
import json
import io
import argparse
import datetime
import contextlib
from collections import defaultdict, Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(REPO_ROOT, "results", "runs")
LOG_FILES = ("calls.jsonl", "phase_log.jsonl")

# ---------------------------------------------------------------- editable price table
# USD per million tokens: (input, output)
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Hybrid estimate (plan doc 2.7): Anthropic model each subtask would use; None keeps the subtask local.
HYBRID_PLAN = {
    "literature review": None,
    "plan formulation": "claude-sonnet-5-5",
    "data preparation": None,
    "running experiments": None,
    "results interpretation": "claude-sonnet-5-5",
    "report writing": "claude-sonnet-5-5",
    "report refinement": "claude-haiku-5-5",
}
# In the hybrid estimate, paper scoring and reviews (calls labelled get_score/review) use this model instead.
HYBRID_SCORING_MODEL = "claude-haiku-5-5"
# Columns of the cost table: label -> Anthropic model for every agent call ("hybrid" uses HYBRID_PLAN).
COST_COLUMNS = {"all Sonnet 5.5": "claude-sonnet-5-5", "all Haiku 5.5": "claude-haiku-5-5", "hybrid (2.7)": "hybrid"}

SUBTASK_ORDER = ["literature review", "plan formulation", "data preparation", "running experiments",
                 "results interpretation", "report writing", "report refinement"]
NO_PHASE = "(no subtask)"


def read_jsonl(path):
    if not os.path.exists(path): return []
    with open(path) as f: return [json.loads(_l) for _l in f if _l.strip()]


def latest_run():
    runs = sorted(_d for _d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, _d))) if os.path.isdir(RUNS_DIR) else []
    if not runs: raise SystemExit(f"No runs in {RUNS_DIR}; pass --run-dir")
    return os.path.join(RUNS_DIR, runs[-1])


def lab_dirs(run_dir):
    """The folder itself if it holds logs, else its subfolders that do (one per paper/lab)."""
    if any(os.path.exists(os.path.join(run_dir, _f)) for _f in LOG_FILES): return [run_dir]
    subs = [os.path.join(run_dir, _d) for _d in sorted(os.listdir(run_dir))]
    found = [_d for _d in subs if os.path.isdir(_d) and any(os.path.exists(os.path.join(_d, _f)) for _f in LOG_FILES)]
    if not found: raise SystemExit(f"No calls.jsonl or phase_log.jsonl in {run_dir} or its subfolders")
    return found


def cost(model, tokens_in, tokens_out):
    if model is None: return 0.0
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def think_label(value):
    return {True: "on", False: "off", None: "default"}.get(value, str(value))


def call_time(record):
    return datetime.datetime.strptime(record["time"], "%Y-%m-%d %H:%M:%S").timestamp()


def copilot_mode(run_dir):
    """copilot-mode from the run's config.yaml (in the lab folder or its parent); None if there is no config."""
    for folder in (run_dir, os.path.dirname(os.path.abspath(run_dir))):
        path = os.path.join(folder, "config.yaml")
        if os.path.exists(path):
            match = re.search(r"^copilot[-_]mode:\s*(\S+)", open(path).read(), re.MULTILINE)
            return bool(match) and match.group(1).strip("'\"").lower() == "true"
    return None


def largest_idle_gap(phase, calls):
    """Longest stretch inside a subtask's window with no model call in flight (call start = end - seconds)."""
    end = call_time(phase)
    cursor, gap = end - phase["seconds"], 0.0
    spans = sorted((call_time(_c) - (_c.get("seconds") or 0), call_time(_c)) for _c in calls if _c.get("phase") == phase["subtask"])
    for start, stop in spans + [(end, end)]:
        gap = max(gap, min(start, end) - cursor)
        cursor = max(cursor, stop)
    return gap


ARXIV_WAIT_LINE = re.compile(r"^arXiv (.+?) for (.+); waiting (\d+(?:\.\d+)?) s")
SUBTASK_LINE = re.compile(r"Beginning subtask: (.+)$")


def source_stats(run_dir, log_path=None):
    """
    Per subtask and source (arxiv, s2, unpaywall, oa): retries (waits after 429/503/timeouts), backoff seconds,
    give-ups and failed searches, from sources.jsonl (arxiv.jsonl in runs before it). arXiv waits in the stdout log
    beyond those (a run logged before either file existed, or the part of a resumed run before it) are added per
    subtask; their subtask is the last "Beginning subtask" line before them.
    """
    def tally(events):
        stats = defaultdict(lambda: {"retries": 0, "backoff_seconds": 0.0, "gave_up": 0, "skipped": 0, "errors": 0})
        for e in events:
            s = stats[(e.get("phase") or NO_PHASE, e.get("source") or "arxiv")]
            if e["event"] == "wait":
                s["retries"] += 1
                s["backoff_seconds"] += e.get("seconds") or 0
            elif e["event"] == "gave_up": s["gave_up"] += 1
            elif e["event"] == "skipped": s["skipped"] += 1
            elif e["event"] == "error": s["errors"] += 1
        return stats
    files = [_f for _f in ("sources.jsonl", "arxiv.jsonl") if os.path.exists(os.path.join(run_dir, _f))]
    stats = tally([_e for _f in files for _e in read_jsonl(os.path.join(run_dir, _f))])
    if log_path:
        log_waits, phase = [], None
        for line in open(log_path, errors="replace"):
            if (m := SUBTASK_LINE.search(line)): phase = m.group(1).strip()
            elif (m := ARXIV_WAIT_LINE.match(line)): log_waits.append({"event": "wait", "phase": phase, "seconds": float(m.group(3))})
        for key, ls in tally(log_waits).items():
            extra = ls["retries"] - stats[key]["retries"] if key in stats else ls["retries"]
            if extra <= 0: continue
            stats[key]["retries"] += extra
            stats[key]["backoff_seconds"] += max(0.0, ls["backoff_seconds"] - stats[key]["backoff_seconds"])
            if "run.log" not in files: files.append("run.log")
    if not stats: return None
    order = lambda _k: (SUBTASK_ORDER.index(_k[0]) if _k[0] in SUBTASK_ORDER else len(SUBTASK_ORDER), _k[1])
    rows = [{"subtask": _k[0], "source": _k[1], **stats[_k]} for _k in sorted(stats, key=order)]
    total = {_k: sum(_r[_k] for _r in rows) for _k in ("retries", "backoff_seconds", "gave_up", "skipped", "errors")}
    return {"from": " + ".join(files), "rows": rows, "total": total}


def lit_review_stats(run_dir):
    """SUMMARY / FULL_TEXT sources and ADD_PAPER outcomes from lit_review.jsonl, or None."""
    events = read_jsonl(os.path.join(run_dir, "lit_review.jsonl"))
    if not events: return None
    count = lambda _evs, _key: dict(sorted(Counter(str(_e.get(_key)) for _e in _evs).items()))
    adds = [_e for _e in events if _e["event"] == "add_paper"]
    added = [_e for _e in adds if _e.get("decision") == "added"]
    return {"summary_by_source": count([_e for _e in events if _e["event"] == "summary"], "source"),
            "full_text_by_source": count([_e for _e in events if _e["event"] == "full_text"], "source"),
            "add_paper": len(adds), "added": len(added),
            "rejected_by_reason": count([_e for _e in adds if _e.get("decision") == "rejected"], "reason"),
            "failed": sum(_e.get("decision") == "failed" for _e in adds),
            "added_notes": count([_e for _e in added if _e.get("reason")], "reason"),
            "added_by_source": count(added, "source"),
            "papers": [{"id": _e.get("id"), "title": _e.get("title"), "source": _e.get("source"), "relevance": _e.get("relevance")} for _e in added]}


def summarize(run_dir, log_path=None):
    calls = read_jsonl(os.path.join(run_dir, "calls.jsonl"))
    phases = read_jsonl(os.path.join(run_dir, "phase_log.jsonl"))
    malformed = read_jsonl(os.path.join(run_dir, "malformed_responses.jsonl")) or read_jsonl(os.path.join(run_dir, "malformed.jsonl"))
    if not calls and not phases:
        raise SystemExit(f"No calls.jsonl or phase_log.jsonl in {run_dir}")

    rows = defaultdict(lambda: {"models": set(), "thinks": set(), "calls": 0, "failed_attempts": 0, "format_repairs": 0,
                                "malformed": 0, "wall_seconds": 0.0, "runs": 0, "model_seconds": 0.0,
                                "human_wait_seconds": 0.0, "human_wait_estimated": False, "ctx_overflow": 0, "output_cap": 0,
                                "tokens_in": 0, "tokens_out": 0, "scoring_tokens_in": 0, "scoring_tokens_out": 0,
                                "query_local_calls": 0, "query_local_seconds": 0.0,
                                "query_local_tokens_in": 0, "query_local_tokens_out": 0})
    for c in calls:
        r = rows[c.get("phase") or NO_PHASE]
        # truncated prompt or reply cut off at num_ctx (flagged by inference.query_model), query_local included
        r["ctx_overflow"] += bool(c.get("truncated") or c.get("context_full"))
        # reply stopped at the call's max_tokens (review and scoring calls)
        r["output_cap"] += bool(c.get("output_cap"))
        if c.get("where") == "query_local":
            r["query_local_calls"] += c["ok"]
            r["query_local_seconds"] += c.get("seconds") or 0
            r["query_local_tokens_in"] += c.get("tokens_in") or 0
            r["query_local_tokens_out"] += c.get("tokens_out") or 0
            continue
        r["models"].add(c["model"])
        r["thinks"].add(think_label(c.get("think")))
        r["model_seconds"] += c.get("seconds") or 0
        if not c["ok"]:
            r["failed_attempts"] += 1
            continue
        r["calls"] += 1
        r["format_repairs"] += c.get("stage") == "repair"
        r["tokens_in"] += c.get("tokens_in") or 0
        r["tokens_out"] += c.get("tokens_out") or 0
        if c.get("where") == "get_score/review":
            r["scoring_tokens_in"] += c.get("tokens_in") or 0
            r["scoring_tokens_out"] += c.get("tokens_out") or 0
    estimate_wait = any("human_wait_seconds" not in _p for _p in phases) and copilot_mode(run_dir)
    for p in phases:
        r = rows[p["subtask"]]
        if "human_wait_seconds" in p: wait = p["human_wait_seconds"]
        elif estimate_wait:
            wait = largest_idle_gap(p, calls)
            r["human_wait_estimated"] = True
        else: wait = 0.0
        r["human_wait_seconds"] += wait
        r["wall_seconds"] += p["seconds"] - wait
        r["runs"] += 1
        if p.get("model"): r["models"].add(p["model"])
        r["thinks"].add(think_label(p.get("think")))
    for m in malformed:
        rows[m.get("phase") or NO_PHASE]["malformed"] += 1

    out = []
    for name in sorted(rows, key=lambda _n: SUBTASK_ORDER.index(_n) if _n in SUBTASK_ORDER else len(SUBTASK_ORDER)):
        r = rows[name]
        # the thinking setting the subtask ran with; call records say "default" for non-ollama models
        thinks = sorted(r["thinks"] - {"default"}) or ["default"]
        row = {"subtask": name, **{k: v for k, v in r.items() if k not in ("models", "thinks")},
               "models": sorted(_m.replace("ollama:", "") for _m in r["models"]), "think": "/".join(thinks), "cost_usd": {}}
        for label, model in COST_COLUMNS.items():
            if model != "hybrid":
                row["cost_usd"][label] = cost(model, r["tokens_in"], r["tokens_out"])
                continue
            phase_model = HYBRID_PLAN.get(name)
            scoring_in, scoring_out = r["scoring_tokens_in"], r["scoring_tokens_out"]
            row["cost_usd"][label] = (cost(phase_model, r["tokens_in"] - scoring_in, r["tokens_out"] - scoring_out)
                                      + cost(HYBRID_SCORING_MODEL, scoring_in, scoring_out))
        out.append(row)

    log_info = None
    if log_path:
        text = open(log_path, errors="replace").read()
        # copilot mode prints the reviews twice; only the "Reviews:" block is counted
        reviews = re.findall(r"^Reviews: Reviewer #1:\n\(([-\d.]+|None),.*?^Reviewer #2:\n\(([-\d.]+|None),.*?^Reviewer #3:\n\(([-\d.]+|None),",
                             text, re.MULTILINE | re.DOTALL)
        log_info = {"inference_exceptions": text.count("Inference Exception"),
                    "experiment_scores": [float(_s) for _s in re.findall(r"Running experiments completed, reward function score: ([-\d.]+)", text)],
                    "paper_scores": [float(_s) for _s in re.findall(r"Report writing completed, reward function score: ([-\d.]+)", text)],
                    "review_scores": [None if _s == "None" else float(_s) for _block in reviews for _s in _block]}
    return {"run_dir": run_dir, "subtasks": out, "log": log_info, "wait_logged": any("human_wait_seconds" in _p for _p in phases),
            "sources": source_stats(run_dir, log_path), "lit_review": lit_review_stats(run_dir)}


def fmt_s(seconds):
    return f"{seconds / 60:.1f} min" if seconds >= 120 else f"{seconds:.0f} s"


def print_markdown(summary):
    rows = summary["subtasks"]
    print(f"# Run summary: {summary['run_dir']}\n")
    def wait(r):
        if not r["runs"] or (not r["human_wait_seconds"] and not r["human_wait_estimated"] and not summary.get("wait_logged")): return "-"
        return ("~" if r["human_wait_estimated"] else "") + fmt_s(r["human_wait_seconds"])
    print("| Subtask | Model | Think | Calls | Failed attempts | Format repairs | Malformed | Ctx overflow | Output cap | Wall time | Human wait | Model time | Tokens in | Tokens out |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['subtask']} | {', '.join(r['models'])} | {r['think']} | {r['calls']} | {r['failed_attempts']} | {r['format_repairs']} "
              f"| {r['malformed']} | {r['ctx_overflow']} | {r['output_cap']} | {fmt_s(r['wall_seconds']) if r['runs'] else '-'} | {wait(r)} | {fmt_s(r['model_seconds'])} "
              f"| {r['tokens_in']:,} | {r['tokens_out']:,} |")
    tot = lambda k: sum(_r[k] for _r in rows)
    total_wait = {"runs": tot("runs"), "human_wait_seconds": tot("human_wait_seconds"),
                  "human_wait_estimated": any(_r["human_wait_estimated"] for _r in rows)}
    print(f"| **Total** | | | {tot('calls')} | {tot('failed_attempts')} | {tot('format_repairs')} | {tot('malformed')} | {tot('ctx_overflow')} | {tot('output_cap')} "
          f"| {fmt_s(tot('wall_seconds')) if tot('runs') else '-'} | {wait(total_wait)} | {fmt_s(tot('model_seconds'))} "
          f"| {tot('tokens_in'):,} | {tot('tokens_out'):,} |")
    print("\nCtx overflow counts calls whose prompt Ollama truncated or whose reply hit the context limit (logged since "
          "the truncation check was added; older runs show 0). Output cap counts review and scoring replies cut off at their "
          "max_tokens cap (inference.SCORING_MAX_TOKENS, thinking included; logged since the cap was added). Wall time comes from phase_log.jsonl and includes code execution but not human wait (copilot prompts); "
          "subtask time = wall time + human wait. ~ = estimated from the largest gap between model calls (run logged before "
          "human_wait_seconds existed). Model time sums the calls (including failed attempts); query_local calls run in "
          "parallel threads, so their model time can exceed wall time.")

    if any(_r["query_local_calls"] for _r in rows):
        print("\nExperiment code (query_local), not in the API cost:\n")
        print("| Subtask | Calls | Model time | Tokens in | Tokens out |\n|---|---|---|---|---|")
        for r in rows:
            if r["query_local_calls"]:
                print(f"| {r['subtask']} | {r['query_local_calls']} | {fmt_s(r['query_local_seconds'])} "
                      f"| {r['query_local_tokens_in']:,} | {r['query_local_tokens_out']:,} |")

    if summary.get("lit_review"):
        lr = summary["lit_review"]
        fmt = lambda _d: ", ".join(f"{_k} {_v}" for _k, _v in _d.items()) or "none"
        print("\nLiterature review (lit_review.jsonl):\n")
        print(f"- SUMMARY searches by source: {fmt(lr['summary_by_source'])}")
        print(f"- FULL_TEXT by source: {fmt(lr['full_text_by_source'])}")
        print(f"- ADD_PAPER: {lr['add_paper']} attempts, {lr['added']} added, rejected: {fmt(lr['rejected_by_reason'])}, "
              f"failed (bad ID / no text): {lr['failed']}")
        if lr["added_notes"]: print(f"- Added without a RELATED verdict: {fmt(lr['added_notes'])}")
        print(f"- Added papers by text source: {fmt(lr['added_by_source'])}")
        for p in lr["papers"]: print(f"  - {p['id']} {p['title'] or ''} [{p['source']}]: {p['relevance'] or '(no relevance line)'}")

    if summary.get("sources"):
        src = summary["sources"]
        print(f"\nPaper sources (from {src['from']}): retries after 429/503/timeouts, time slept between them, "
              "lookups that ran out of backoff budget, lookups skipped because the source had given up earlier in "
              "the run, and searches that failed otherwise:\n")
        print("| Subtask | Source | Retries | Backoff time | Gave up | Skipped | Errors |\n|---|---|---|---|---|---|---|")
        for r in src["rows"] + [{"subtask": "**Total**", "source": "", **src["total"]}]:
            print(f"| {r['subtask']} | {r['source']} | {r['retries']} | {fmt_s(r['backoff_seconds'])} | {r['gave_up']} "
                  f"| {r.get('skipped', 0)} | {r['errors']} |")

    print("\nEstimated Anthropic API cost for the agent calls (USD; local token counts, so +/-20%):\n")
    print("| Subtask | " + " | ".join(COST_COLUMNS) + " |\n|---|" + "---|" * len(COST_COLUMNS))
    for r in rows:
        hybrid = HYBRID_PLAN.get(r["subtask"])
        print(f"| {r['subtask']} | " + " | ".join(
            f"{r['cost_usd'][_l]:.3f}" + (f" ({hybrid.replace('claude-', '')})" if COST_COLUMNS[_l] == "hybrid" and hybrid else
                                          " (local)" if COST_COLUMNS[_l] == "hybrid" else "") for _l in COST_COLUMNS) + " |")
    print("| **Total** | " + " | ".join(f"**{sum(_r['cost_usd'][_l] for _r in rows):.3f}**" for _l in COST_COLUMNS) + " |")
    print("\nPrices (USD per MTok in/out): " + ", ".join(f"{_m} {_p[0]}/{_p[1]}" for _m, _p in PRICES.items())
          + f". Hybrid scores papers and reviews with {HYBRID_SCORING_MODEL}. Edit PRICES / HYBRID_PLAN at the top of this script.")

    if summary["log"]:
        log = summary["log"]
        scores = lambda _l, _fmt: ", ".join("failed" if _s is None else format(_s, _fmt) for _s in _l) or "none"
        print(f"\nFrom the log: {log['inference_exceptions']} 'Inference Exception' lines.")
        print(f"- Experiment score (mle-solver reward, 0-1): {scores(log['experiment_scores'], '.2f')}")
        print(f"- In-loop best paper score (max over attempts, by the reward model; not comparable across scorers, 0-10): "
              f"{scores(log['paper_scores'], '.2f')}")
        print(f"- Report-refinement reviews (0-10): {scores(log['review_scores'], '.2f')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", help="run folder (default: the newest in results/runs/), or one lab folder")
    parser.add_argument("--log", help="the run's stdout log (default: <run folder>/run.log if present)")
    parser.add_argument("--json", help="also write the summary as JSON here")
    parser.add_argument("--no-save", action="store_true", help="do not write summary.md / summary.json into the run folder")
    args = parser.parse_args()
    run_dir = args.run_dir or latest_run()
    log = args.log or (os.path.join(run_dir, "run.log") if os.path.exists(os.path.join(run_dir, "run.log")) else None)
    summaries, markdown = [], io.StringIO()
    for _i, _lab in enumerate(lab_dirs(run_dir)):
        if _i: print(file=markdown)
        # the stdout log covers the whole run; report it with the first lab only
        summaries.append(summarize(_lab, log if _i == 0 else None))
        with contextlib.redirect_stdout(markdown): print_markdown(summaries[-1])
    print(markdown.getvalue(), end="")
    data = summaries[0] if len(summaries) == 1 else summaries
    json_paths = ([args.json] if args.json else []) + ([] if args.no_save else [os.path.join(run_dir, "summary.json")])
    for path in json_paths:
        with open(path, "w") as f: json.dump(data, f, indent=1)
    if not args.no_save:
        with open(os.path.join(run_dir, "summary.md"), "w") as f: f.write(markdown.getvalue())
        print(f"\nSaved {os.path.join(run_dir, 'summary.md')} and summary.json")


if __name__ == "__main__":
    main()
