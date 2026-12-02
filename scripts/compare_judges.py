"""
Agreement between two literature-review judges: two eval_lit_review.py CSVs over the same reviews, each scored by a
different judge model (0 unrelated, 1 related, 2 directly useful).

The main figures count each distinct paper once (a judge scores a paper once per topic; repeats that added the same
paper reuse that score); agreement over every CSV row (papers weighted by how often reviews added them) is shown too.
Reports exact agreement, agreement within 1 point, Cohen's kappa (unweighted and linear-weighted), the 3x3 confusion
matrix and every paper the judges disagree on, with both reasons.

Usage (from the repo root):
    python scripts/compare_judges.py results/eval/<judge A>.csv results/eval/<judge B>.csv \
        [--names "qwen3.8:27b" "gemma4:31b"] [--out results/eval/judge_agreement.md]
"""
import os
import csv
import sys
import argparse
from collections import Counter

LEVELS = (0, 1, 2)


def read_scores(path):
    """{(lab, paper id, n-th time that review added it): row} with score as int or None."""
    with open(path, newline="") as f: rows = list(csv.DictReader(f))
    out, seen = {}, Counter()
    for r in rows:
        r = dict(r)
        r["score"] = int(r["score"]) if r.get("score") not in (None, "", "None") else None
        seen[(r["lab"], r["id"])] += 1
        out[(r["lab"], r["id"], seen[(r["lab"], r["id"])])] = r
    return out


def kappa(pairs, weighted=False):
    """Cohen's kappa over (a, b) score pairs; linear weights when weighted."""
    n = len(pairs)
    if not n: return None
    w = (lambda a, b: 1 - abs(a - b) / (len(LEVELS) - 1)) if weighted else (lambda a, b: float(a == b))
    observed = sum(w(a, b) for a, b in pairs) / n
    pa, pb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(w(a, b) * pa[a] / n * pb[b] / n for a in LEVELS for b in LEVELS)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def agreement(pairs):
    n = len(pairs)
    return {"n": n, "exact": sum(a == b for a, b in pairs) / n if n else None,
            "within1": sum(abs(a - b) <= 1 for a, b in pairs) / n if n else None,
            "kappa": kappa(pairs), "kappa_linear": kappa(pairs, weighted=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_a")
    parser.add_argument("csv_b")
    parser.add_argument("--names", nargs=2, default=None, help="judge labels (default: the CSV file names)")
    parser.add_argument("--out", help="also write the report to this markdown file")
    args = parser.parse_args()
    name_a, name_b = args.names or (os.path.basename(args.csv_a), os.path.basename(args.csv_b))
    a, b = read_scores(args.csv_a), read_scores(args.csv_b)
    common = sorted(set(a) & set(b))
    only = len(set(a) ^ set(b))

    row_pairs = [(a[k]["score"], b[k]["score"]) for k in common if a[k]["score"] is not None and b[k]["score"] is not None]
    papers = {}
    for k in common:
        papers.setdefault(k[1], (a[k], b[k]))
    paper_pairs = {pid: (ra["score"], rb["score"]) for pid, (ra, rb) in papers.items()
                   if ra["score"] is not None and rb["score"] is not None}
    unscored = len(papers) - len(paper_pairs)

    pct = lambda v: "-" if v is None else f"{v:.0%}"
    num = lambda v: "-" if v is None else f"{v:.2f}"
    lines = [f"# Judge agreement: {name_a} vs {name_b}", "",
             f"A: `{args.csv_a}`  ", f"B: `{args.csv_b}`", "",
             "Scores: 0 unrelated, 1 related, 2 directly useful.", "",
             "| Basis | Pairs | Exact | Within 1 | Cohen's kappa | Linear-weighted kappa |", "|---|---|---|---|---|---|"]
    for basis, pairs in (("distinct papers", list(paper_pairs.values())), ("all CSV rows", row_pairs)):
        s = agreement(pairs)
        lines.append(f"| {basis} | {s['n']} | {pct(s['exact'])} | {pct(s['within1'])} | {num(s['kappa'])} | {num(s['kappa_linear'])} |")
    notes = []
    if only: notes.append(f"{only} rows appear in only one CSV and are left out.")
    if unscored: notes.append(f"{unscored} papers lack a valid score from one judge and are left out.")
    if notes: lines += [""] + notes

    counts = Counter(paper_pairs.values())
    lines += ["", f"Confusion matrix (distinct papers; rows {name_a}, columns {name_b}):", "",
              "| | " + " | ".join(f"B={_l}" for _l in LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for la in LEVELS:
        lines.append(f"| A={la} | " + " | ".join(str(counts[(la, lb)]) for lb in LEVELS) + " |")
    mean = lambda vs: sum(vs) / len(vs) if vs else None
    lines += ["", f"Mean score over distinct papers: {name_a} {num(mean([_a for _a, _ in paper_pairs.values()]))}, "
                  f"{name_b} {num(mean([_b for _, _b in paper_pairs.values()]))}."]

    disagree = sorted((pid for pid, (sa, sb) in paper_pairs.items() if sa != sb), key=lambda p: (-abs(paper_pairs[p][0] - paper_pairs[p][1]), p))
    lines += ["", f"Disagreements ({len(disagree)} of {len(paper_pairs)} papers):", ""]
    if disagree:
        lines += [f"| Paper | Title | {name_a} | {name_b} | {name_a} reason | {name_b} reason |", "|---|---|---|---|---|---|"]
        clean = lambda t: (t or "").replace("|", "/").replace("\n", " ")
        for pid in disagree:
            ra, rb = papers[pid]
            lines.append(f"| {pid} | {clean(ra.get('title') or rb.get('title'))} | {ra['score']} | {rb['score']} "
                         f"| {clean(ra.get('reason'))} | {clean(rb.get('reason'))} |")
    else: lines.append("None.")

    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        with open(args.out, "w") as f: f.write(report)
        print(f"Written to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
