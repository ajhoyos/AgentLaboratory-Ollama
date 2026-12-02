"""
Smoke test for the external tools the pipeline uses, without any LLM call: arXiv search and full text, Semantic
Scholar search, a Semantic Scholar lookup with its open-access PDF, Unpaywall, the local PDF library, paper-ID
parsing, Hugging Face dataset search, the MATH-500 test split, and the code executor.

Needs network access (arXiv, Semantic Scholar, a PDF host, Hugging Face). Each network lookup is made at most once
per run and comes from the disk cache (results/cache/) when present; --no-arxiv-cache skips reading the cache for the
paper sources. A check that fails because a source keeps answering 429/503 is reported as RATE-LIMITED, not FAIL;
Unpaywall is SKIPped unless $AGENTLAB_UNPAYWALL_EMAIL is set. The local-library, source-skip and paper-ID checks
are offline.
Exit code: 0 all passed (or skipped), 1 any check failed, 2 only rate-limited.

Usage (from the repo root):
    python scripts/smoke_tools.py [--no-arxiv-cache]
"""
import os
import sys
import glob
import time
import shutil
import argparse
import tempfile
import traceback

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import tools
import paper_sources as ps
from tools import ArxivSearch, SourceRateLimited, HFDataSearch, execute_code
from utils import last_boxed_only_string, remove_boxed, is_equiv
from datasets import load_dataset

FULL_TEXT_PAPER = "2309.02144"
SEARCH_QUERY = "chain of thought prompting for math word problems"
# an ACL Anthology paper: Semantic Scholar lists an open-access PDF on aclanthology.org
OA_PAPER_DOI = "10.18653/v1/2020.acl-main.463"
# a rate-limited smoke test should fail in about 1.5 min, not after the pipeline's budgets
tools.ARXIV.max_wait, ps.S2.max_wait, ps.OA.max_wait, ps.UNPAYWALL.max_wait = 90, 90, 60, 60
SOURCES = [tools.ARXIV, ps.S2, ps.OA, ps.UNPAYWALL]
USE_ARXIV_CACHE = True


class Skip(Exception):
    """The check cannot run here (missing optional configuration)."""


def arxiv_fetch(fn, source=None):
    """Run one lookup; (result, 'network' or 'cache', requests made not counting retries after 429/503, detail)."""
    srcs = [source] if source else SOURCES
    before = [(_s.stats["requests"], _s.stats["busy_retries"]) for _s in srcs]
    result = fn()
    retries = sum(_s.stats["busy_retries"] - _b[1] for _s, _b in zip(srcs, before))
    made = sum(_s.stats["requests"] - _b[0] for _s, _b in zip(srcs, before)) - retries
    detail = ("network" if made else "cache") + f", {made} request{'s' if made > 1 else ''}" + (f" + {retries} retries after 429/503" if retries else "")
    return result, "network" if made else "cache", made, detail


def check_cached_again(fn, expected):
    """The same lookup again must come from the disk cache with no request."""
    again, source, made, _ = arxiv_fetch(fn)
    assert source == "cache" and made == 0 and again == expected, f"second lookup was not a cache hit ({made} requests)"


def check_arxiv_search():
    search = lambda use_cache: ArxivSearch().find_papers_by_str(SEARCH_QUERY, N=3, use_cache=use_cache)
    papers, source, made, detail = arxiv_fetch(lambda: search(USE_ARXIV_CACHE))
    assert papers is not None, "find_papers_by_str returned None (all retries failed)"
    assert "arXiv paper ID:" in papers, f"no paper IDs in result: {papers[:200]!r}"
    assert made <= 1, f"{made} arXiv requests for one search"
    check_cached_again(lambda: search(True), papers)
    return f"{papers.count('arXiv paper ID:')} papers ({detail})"


def check_arxiv_full_text():
    tmp_pattern = os.path.join(tempfile.gettempdir(), "agentlab-arxiv-*")
    tmp_before = set(glob.glob(tmp_pattern))
    fetch = lambda use_cache: ArxivSearch().retrieve_full_paper_text(FULL_TEXT_PAPER, use_cache=use_cache)
    text, source, made, detail = arxiv_fetch(lambda: fetch(USE_ARXIV_CACHE))
    assert text != "EXTRACTION FAILED", "PDF text extraction failed"
    assert len(text) > 1000 and "--- Page 1 ---" in text, f"unexpected text ({len(text)} chars): {text[:200]!r}"
    assert made <= 1, f"{made} arXiv requests for one PDF"
    assert not os.path.exists("downloaded-paper.pdf"), "downloaded-paper.pdf left in the working directory"
    assert set(glob.glob(tmp_pattern)) == tmp_before, "temporary PDF directory was not removed"
    check_cached_again(lambda: fetch(True), text)
    return f"{len(text)} chars, {text.count('--- Page ')} pages ({detail})"


def check_s2_search():
    search = lambda use_cache: ps.s2_search(SEARCH_QUERY, 3, use_cache)
    papers, source, made, detail = arxiv_fetch(lambda: search(USE_ARXIV_CACHE), ps.S2)
    assert papers and all(_p.get("paperId") and _p.get("title") for _p in papers), f"no usable results: {str(papers)[:200]}"
    assert made <= 1, f"{made} Semantic Scholar requests for one search"
    check_cached_again(lambda: search(True), papers)
    ids = [ps.display_id(_p) for _p in papers]
    return f"{len(papers)} papers {ids} ({detail}; {'API key' if ps.S2_KEY else 'no API key'})"


def check_s2_open_access():
    """S2 lookup by DOI, then its open-access PDF (not arXiv), downloaded and extracted once; the text is cached."""
    def fetch(use_cache):
        meta = ps.s2_paper(ps.normalize_paper_id(OA_PAPER_DOI), use_cache)
        assert meta, f"Semantic Scholar does not know {OA_PAPER_DOI}"
        url = ps.oa_pdf_url(meta)
        assert url and "arxiv.org" not in url, f"no non-arXiv open-access PDF listed: {url!r} (pick another OA_PAPER_DOI)"
        cached = ps.PAPERS.cache_read("smoke_oa", url) if use_cache else None
        if cached: return url, cached["text"]
        text, pages = ps.pdf_to_text(ps.fetch_pdf(url, f"PDF {url}"))
        ps.PAPERS.cache_write("smoke_oa", url, {"url": url, "text": text, "pages": pages})
        return url, text
    (url, text), source, made, detail = arxiv_fetch(lambda: fetch(USE_ARXIV_CACHE))
    assert len(text) > 5000 and "--- Page 1 ---" in text, f"unexpected text ({len(text)} chars)"
    assert made <= 2, f"{made} requests for one lookup and one PDF"
    check_cached_again(lambda: fetch(True), (url, text))
    return f"{len(text)} chars, {text.count('--- Page ')} pages from {url.split('/')[2]} ({detail})"


def check_unpaywall():
    if not ps.UNPAYWALL_EMAIL: raise Skip("set AGENTLAB_UNPAYWALL_EMAIL to check Unpaywall")
    lookup = lambda use_cache: ps.PaperSearch()._unpaywall_pdf_url(OA_PAPER_DOI, use_cache)
    url, source, made, detail = arxiv_fetch(lambda: lookup(USE_ARXIV_CACHE), ps.UNPAYWALL)
    assert url and url.startswith("http"), f"no open-access PDF URL for {OA_PAPER_DOI}: {url!r}"
    check_cached_again(lambda: lookup(True), url)
    return f"{url} ({detail})"


def make_pdf(lines, title=None):
    """A one-page PDF whose text layer holds the given lines, optionally with a /Title."""
    esc = lambda t: t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = "BT /F1 9 Tf 40 760 Td 11 TL " + " ".join(f"({esc(_l)}) '" for _l in lines) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(content)} >>\nstream\n{content}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    if title: objs.append(f"<< /Title ({esc(title)}) >>")
    out, offsets = "%PDF-1.4\n", []
    for _i, _o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{_i} 0 obj\n{_o}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{_o:010d} 00000 n \n" for _o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R" + (f" /Info {len(objs)} 0 R" if title else "") + f" >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def check_local_library():
    """Offline: FULL_TEXT finds hand-made PDFs in a temporary local library by DOI and by title."""
    body = [f"Line {_i}: anchored reasoning prompts improve accuracy on competition math problems." for _i in range(12)]
    doi, title = "10.9999/agentlab.smoke.local", "Anchored Prompting for Competition Mathematics"
    lib, cache = tempfile.mkdtemp(prefix="agentlab-lib-"), tempfile.mkdtemp(prefix="agentlab-cache-")
    saved = (ps.s2_paper, ps.UNPAYWALL_EMAIL, ps.PAPERS.cache_dir)
    try:
        with open(os.path.join(lib, "by-doi.pdf"), "wb") as f: f.write(make_pdf(["A Paper Found By Its DOI", f"doi:{doi}"] + body))
        with open(os.path.join(lib, "by-title.pdf"), "wb") as f: f.write(make_pdf([title] + body, title=title))
        # Semantic Scholar knows titles but no open-access copies; nothing touches the network
        ps.s2_paper = lambda ref, use_cache=True: {"title": title if ref.kind == "s2" else "A Paper Found By Its DOI",
                                                    "externalIds": {}, "openAccessPdf": None}
        ps.UNPAYWALL_EMAIL, ps.PAPERS.cache_dir = None, cache
        engine = ps.PaperSearch(local_library=lib)
        by_doi, by_title = engine.fetch_paper(f"doi:{doi}"), engine.fetch_paper("f" * 40)
        assert by_doi["source"] == "local library" and by_doi["detail"].endswith("by-doi.pdf"), by_doi["source"]
        assert by_title["source"] == "local library" and by_title["detail"].endswith("by-title.pdf"), by_title["source"]
        assert engine.retrieve_full_paper_text(doi).startswith("[Full text source: local library")
    finally:
        ps.s2_paper, ps.UNPAYWALL_EMAIL, ps.PAPERS.cache_dir = saved
        shutil.rmtree(lib, ignore_errors=True); shutil.rmtree(cache, ignore_errors=True)
    return "found by DOI and by title"


def check_source_skip():
    """
    Offline: a source that gives up is skipped for the rest of the run (no request, a 'skipped' event, cache hits
    still served) until reset_sources(); a source with skip_after_give_up=False keeps trying.
    """
    import json
    calls = {"n": 0}
    def busy():
        calls["n"] += 1
        raise tools.SourceBusy(429, None, "https://example.invalid/busy")
    tmp = tempfile.mkdtemp(prefix="agentlab-skip-")
    log, saved_log = os.path.join(tmp, "sources.jsonl"), os.environ.get("AGENTLAB_SOURCES_LOG")
    # max_wait 0: the first 429 spends the whole budget, so nothing sleeps
    src = tools.PoliteSource("smoke_skip", "Smoke source", 0, 0, cache_dir=os.path.join(tmp, "cache"))
    keep = tools.PoliteSource("smoke_keep", "Smoke source (no skip)", 0, 0, cache_dir=os.path.join(tmp, "cache2"),
                              skip_after_give_up=False)
    try:
        os.environ["AGENTLAB_SOURCES_LOG"] = log
        src.cache_write("search", "q", {"result": "cached"})
        for expect_calls in (1, 1):  # gives up, then skipped without running fn
            try: src.call(busy, "lookup"); raise AssertionError("call() returned after a 429")
            except SourceRateLimited: pass
            assert calls["n"] == expect_calls, f"fn ran {calls['n']} times, expected {expect_calls}"
        assert src.stats["skipped"] == 1 and src.stats["requests"] == 0, src.stats
        assert src.cache_read("search", "q")["result"] == "cached", "cache read failed after the give-up"
        events = [json.loads(_l)["event"] for _l in open(log)]
        assert events == ["gave_up", "skipped"], events
        tools.reset_sources()
        try: src.call(busy, "lookup")
        except SourceRateLimited: pass
        assert calls["n"] == 2, "reset_sources() did not let the source be called again"
        for expect_calls in (3, 4):
            try: keep.call(busy, "lookup")
            except SourceRateLimited: pass
            assert calls["n"] == expect_calls, "a source with skip_after_give_up=False was skipped"
        assert ps.OA.skip_after_give_up is False and ps.S2.skip_after_give_up and tools.ARXIV.skip_after_give_up
    finally:
        if saved_log is None: os.environ.pop("AGENTLAB_SOURCES_LOG", None)
        else: os.environ["AGENTLAB_SOURCES_LOG"] = saved_log
        for _s in (src, keep):
            if _s in tools._SOURCES: tools._SOURCES.remove(_s)
        shutil.rmtree(tmp, ignore_errors=True)
    return "skipped after give-up, cache still served, reset_sources() re-enables; OA hosts never skipped"


def check_paper_ids():
    cases = {"2309.02144v1": ("arxiv", "2309.02144v1"), "arXiv:2309.02144": ("arxiv", "2309.02144"),
             "https://arxiv.org/abs/2309.02144": ("arxiv", "2309.02144"), "10.48550/arXiv.2309.02144": ("arxiv", "2309.02144"),
             "doi:10.18653/v1/N19-1423": ("doi", "10.18653/v1/N19-1423"), "https://doi.org/10.1038/nature14539": ("doi", "10.1038/nature14539"),
             "df2b0e26d0599ce3e70df8a9da02e51594e0e992": ("s2", "df2b0e26d0599ce3e70df8a9da02e51594e0e992"),
             "CorpusId:52967399": ("s2", "CorpusId:52967399"), "not a paper": None}
    bad = {_k: ps.normalize_paper_id(_k) for _k, _v in cases.items() if (tuple(ps.normalize_paper_id(_k) or ()) or None) != _v}
    assert not bad, f"wrong: {bad}"
    return f"{len(cases)} cases"


def check_hf_search():
    engine = HFDataSearch()
    assert len(engine.ds) > 0, "dataset index is empty"
    results = engine.retrieve_ds("math word problems", N=3)
    assert results, "retrieve_ds returned no results"
    # load_dataset_builder failures are swallowed by retrieve_ds; real split info proves it works
    with_splits = [r["id"] for r in results if r["has_test_set"] or r["has_train_set"]]
    assert with_splits, f"no result has split info (load_dataset_builder failing?): {[r['id'] for r in results]}"
    assert all("Dataset ID:" in s for s in engine.results_str(results))
    return f"index {len(engine.ds)} datasets; {len(with_splits)}/{len(results)} results with split info"


def check_math500():
    test = load_dataset("HuggingFaceH4/MATH-500")["test"]
    assert len(test) == 500, f"expected 500 rows, got {len(test)}"
    assert {"problem", "solution", "answer"} <= set(test.column_names), test.column_names
    row = test[0]
    boxed = remove_boxed(last_boxed_only_string(row["solution"]))
    assert is_equiv(boxed, row["answer"]), f"boxed answer {boxed!r} != answer {row['answer']!r}"
    assert not is_equiv("1/2", "3"), "is_equiv accepted unequal answers"
    return f"500 rows; row 0 answer {row['answer']!r}"


def check_executor():
    out = execute_code("print(1+1)")
    assert out.strip() == "2", f"print(1+1) returned {out!r}"
    out = execute_code("raise ValueError('boom')")
    assert "[CODE EXECUTION ERROR]" in out, f"error not reported: {out!r}"
    out = execute_code("import time\ntime.sleep(5)", timeout=1)
    assert "exceeded the timeout" in out, f"timeout not enforced: {out!r}"
    # what generated MATH code does: load the split and use the utils helpers inside the forked executor
    out = execute_code(
        "from datasets import load_dataset\n"
        "ds = load_dataset('HuggingFaceH4/MATH-500')['test'].select(range(2))\n"
        "ok = [is_equiv(remove_boxed(last_boxed_only_string(r['solution'])), r['answer']) for r in ds]\n"
        "print('MATH in executor:', ok)", timeout=300)
    assert "MATH in executor: [True, True]" in out, f"MATH-500 in executor failed: {out[-500:]!r}"
    return "print, error, timeout, MATH-500 in executor"


CHECKS = [
    ("arXiv search", check_arxiv_search),
    ("arXiv full text", check_arxiv_full_text),
    ("S2 search", check_s2_search),
    ("S2 open-access PDF", check_s2_open_access),
    ("Unpaywall", check_unpaywall),
    ("local library", check_local_library),
    ("source skip", check_source_skip),
    ("paper IDs", check_paper_ids),
    ("HF dataset search", check_hf_search),
    ("MATH-500 test split", check_math500),
    ("code executor", check_executor),
]


def main():
    global USE_ARXIV_CACHE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-arxiv-cache", action="store_true", help="query arXiv even if the result is cached")
    USE_ARXIV_CACHE = not parser.parse_args().no_arxiv_cache
    failed = rate_limited = skipped = 0
    for name, check in CHECKS:
        t = time.time()
        try:
            detail = check()
            print(f"PASS          {name:22s} {time.time() - t:6.1f}s  {detail}", flush=True)
        except Skip as e:
            skipped += 1
            print(f"SKIP          {name:22s} {time.time() - t:6.1f}s  {e}", flush=True)
        except SourceRateLimited as e:
            rate_limited += 1
            print(f"RATE-LIMITED  {name:22s} {time.time() - t:6.1f}s  {e}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL          {name:22s} {time.time() - t:6.1f}s  {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    passed = len(CHECKS) - failed - rate_limited - skipped
    print(f"\n{passed}/{len(CHECKS)} checks passed" + (f", {skipped} skipped" if skipped else "")
          + (f", {rate_limited} rate-limited" if rate_limited else "") + (f", {failed} failed" if failed else ""))
    print("Requests this run (incl. retries after 429/503) / cache hits: " + "; ".join(
        f"{_s.label} {_s.stats['requests']} ({_s.stats['busy_retries']}) / {_s.stats['cache_hits']}" for _s in SOURCES))
    sys.exit(1 if failed else 2 if rate_limited else 0)


if __name__ == "__main__":
    main()
