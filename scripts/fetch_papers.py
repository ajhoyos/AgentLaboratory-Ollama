"""
Download seed papers into a local-library folder (the YAML's local-library), through the pipeline's rate-limited
paper sources (tools.ARXIV, paper_sources.S2 / OA / UNPAYWALL and their caches); no retries beyond their backoff.

Seed file: one paper per line, `short_name<TAB>id`, where id is an arXiv ID, a DOI, or `title:<query>`; # comments.
- arXiv ID: the Semantic Scholar title is looked up (to check the ID), then https://arxiv.org/pdf/<id> is downloaded.
- DOI: Semantic Scholar metadata, then the chain below.
- title: Semantic Scholar search (5 hits); the best hit is used only if its title matches the query (similarity
  >= 0.92, or the query is contained in it), otherwise the candidates are reported and nothing is downloaded.
Chain for DOIs and titles: arXiv (if Semantic Scholar lists an arXiv ID), Semantic Scholar's open-access PDF,
Unpaywall by DOI (needs AGENTLAB_UNPAYWALL_EMAIL). Paywalled papers are reported for manual download.

Files are named <arXiv ID or DOI with / -> _>_<short_name>.pdf, so LocalLibrary.find matches them by ID; an existing
file is skipped. Every file is checked with LocalLibrary.find afterwards. Writes <out>/fetch_report.json.
Exit code: 0 all downloaded (or already present), 1 any missing.

The target folder is the `local-library` of the YAML given with --config (the folder the literature review reads);
--out overrides it.

Usage (from the repo root; makes real network calls):
    python scripts/fetch_papers.py <seeds.tsv> --config experiment_configs/<study>.yaml
    python scripts/fetch_papers.py <seeds.tsv> --out <folder>
"""
import os
import re
import sys
import json
import argparse
import difflib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import paper_sources as ps
from tools import _arxiv_call, _arxiv_get, SourceRateLimited

TITLE_MATCH = 0.92


def read_seeds(path):
    seeds = []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"): continue
            name, _, ident = line.rstrip("\n").partition("\t")
            if not ident.strip(): raise ValueError(f"bad seed line (want short_name<TAB>id): {line!r}")
            seeds.append((name.strip(), ident.strip()))
    return seeds


def file_name(ident, name):
    safe_id = ident.replace("/", "_")
    return f"{safe_id}_{name.replace('*', 'star')}.pdf"


def title_match(query, title):
    q, t = ps._norm_title(query), ps._norm_title(title)
    return bool(t) and (difflib.SequenceMatcher(None, q, t).ratio() >= TITLE_MATCH or q in t)


def save(path, content):
    if not content.startswith(b"%PDF"): raise ValueError("not a PDF")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f: f.write(content)
    os.replace(tmp, path)


def fetch_one(name, ident, out, search):
    rec = {"name": name, "seed": ident, "title": None, "arxiv": None, "doi": None, "source": None, "file": None,
           "bytes": None, "tried": []}
    meta = None
    ref = None if ident.startswith("title:") else ps.normalize_paper_id(ident)
    try:
        if ident.startswith("title:"):
            query = ident[len("title:"):].strip()
            hits = ps.s2_search(query, 5)
            match = next((_h for _h in hits if title_match(query, _h.get("title"))), None)
            if match is None:
                rec["tried"].append("Semantic Scholar search: no title match; candidates: " +
                                    " | ".join(f"{_h.get('title')} ({_h.get('year')})" for _h in hits[:5]))
                return rec
            meta = match
        elif ref is None:
            rec["tried"].append(f"{ident!r} is not an arXiv ID, DOI or title: query")
            return rec
        else: meta = ps.s2_paper(ref)
    except Exception as e: rec["tried"].append(f"Semantic Scholar: {type(e).__name__}: {e}")
    ext = (meta or {}).get("externalIds") or {}
    rec["title"] = (meta or {}).get("title")
    rec["arxiv"] = ref.id if ref is not None and ref.kind == "arxiv" else ext.get("ArXiv")
    rec["doi"] = ref.id if ref is not None and ref.kind == "doi" else ext.get("DOI")
    ident_for_name = rec["arxiv"] or rec["doi"]
    if ident_for_name is None:
        rec["tried"].append("no arXiv ID or DOI known")
        return rec
    path = os.path.join(out, file_name(ident_for_name, name))
    rec["file"] = path
    if os.path.exists(path):
        rec.update(source="already present", bytes=os.path.getsize(path))
        return rec

    def attempt(source, get):
        try:
            content = get()
            save(path, content)
            rec.update(source=source, bytes=len(content))
            return True
        except SourceRateLimited as e: rec["tried"].append(f"{source}: rate-limited ({e})")
        except Exception as e: rec["tried"].append(f"{source}: {type(e).__name__}: {e}")
        return False

    if rec["arxiv"] and attempt("arXiv", lambda: _arxiv_call(lambda: _arxiv_get(f"https://arxiv.org/pdf/{rec['arxiv']}"),
                                                              f"PDF {rec['arxiv']}")):
        return rec
    url = ps.oa_pdf_url(meta)
    if url and "arxiv.org" not in url:
        if attempt("open-access PDF", lambda: ps.fetch_pdf(url, f"PDF {url[:80]}")): return rec
    elif not url: rec["tried"].append("Semantic Scholar: no open-access PDF listed")
    if rec["doi"]:
        if not ps.UNPAYWALL_EMAIL: rec["tried"].append("Unpaywall: skipped (AGENTLAB_UNPAYWALL_EMAIL not set)")
        else:
            try: uurl = search._unpaywall_pdf_url(rec["doi"])
            except Exception as e:
                uurl = None
                rec["tried"].append(f"Unpaywall: {type(e).__name__}: {e}")
            if uurl and attempt("Unpaywall", lambda: ps.fetch_pdf(uurl, f"PDF {uurl[:80]}")): return rec
            if not uurl: rec["tried"].append(f"Unpaywall: no open-access PDF for {rec['doi']}")
    rec["file"] = None
    return rec


def library_from_config(ap, config):
    if not config: ap.error("give --config <yaml> (its local-library) or --out <folder>")
    import yaml
    with open(config) as f: data = yaml.safe_load(f) or {}
    lib = data.get("local-library")
    if not lib: ap.error(f"{config} has no local-library; set it or use --out")
    return lib


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("seeds")
    ap.add_argument("--config", help="experiment YAML; its local-library is the target folder")
    ap.add_argument("--out", help="target folder (created if missing); overrides the YAML's local-library")
    args = ap.parse_args()
    out = args.out or library_from_config(ap, args.config)
    out = os.path.abspath(os.path.expanduser(out))
    os.makedirs(out, exist_ok=True)
    search = ps.PaperSearch()
    records = []
    for name, ident in read_seeds(args.seeds):
        rec = fetch_one(name, ident, out, search)
        records.append(rec)
        print(f"{'OK  ' if rec['source'] else 'MISS'} {name}: {rec['source'] or '; '.join(rec['tried'])}", flush=True)
    library = ps.LocalLibrary(out)
    for rec in records:
        if rec["source"]:
            found = library.find(doi=rec["doi"], arxiv_id=rec["arxiv"])
            rec["library_match"] = found == rec["file"]
    with open(os.path.join(out, "fetch_report.json"), "w") as f: json.dump(records, f, indent=2)

    print("\n| Paper | ID | Semantic Scholar title | Source | File | Size |")
    print("|---|---|---|---|---|---|")
    for r in records:
        size = f"{r['bytes'] / 1e6:.1f} MB" if r["bytes"] else "-"
        print(f"| {r['name']} | {r['arxiv'] or r['doi'] or r['seed']} | {r['title'] or '-'} | {r['source'] or 'MISSING'} "
              f"| {os.path.basename(r['file']) if r['file'] else '-'} | {size} |")
    missing = [r for r in records if not r["source"]]
    unmatched = [r for r in records if r["source"] and not r.get("library_match")]
    print(f"\nDownloaded or present: {len(records) - len(missing)}/{len(records)}; report {os.path.join(out, 'fetch_report.json')}")
    if unmatched: print("NOT matched by LocalLibrary.find: " + ", ".join(r["name"] for r in unmatched))
    if missing:
        print("\nNot downloaded (get these through your institution):")
        for r in missing:
            print(f"- {r['name']} ({r['doi'] and 'DOI ' + r['doi'] or r['seed']}): {'; '.join(r['tried'])}")
    return 1 if missing or unmatched else 0


if __name__ == "__main__":
    sys.exit(main())
