"""
Literature-review paper sources: Semantic Scholar search (arXiv as fallback) and paper lookup by arXiv ID, DOI or
Semantic Scholar ID. Every request goes through a PoliteSource (tools.py): paced, bounded backoff, disk cache.

Environment:
    SEMANTIC_SCHOLAR_API_KEY (or S2_API_KEY)   optional; without it requests share S2's public pool and 429 often
    AGENTLAB_S2_MAX_WAIT                         backoff budget per lookup in seconds (default 300)
    AGENTLAB_UNPAYWALL_EMAIL                     optional; Unpaywall requires an email, the step is skipped without it
    AGENTLAB_OA_MAX_WAIT, AGENTLAB_UNPAYWALL_MAX_WAIT   backoff budgets for PDF hosts / Unpaywall (default 120)

FULL_TEXT tries, in order: arXiv, the open-access PDF Semantic Scholar lists, Unpaywall (by DOI), the local PDF
library (YAML local-library), and finally the abstract. A failed or rate-limited step falls through to the next.
A source that gives up (backoff budget spent) is skipped for the rest of the run (tools.PoliteSource), except the
open-access PDF hosts: they share one session, and one slow host should not block the others.
"""
import io
import os
import re
import json
import difflib
from collections import namedtuple

import requests
from pypdf import PdfReader

from tools import PoliteSource, S2RateLimited, SourceRateLimited, ArxivSearch

S2_API = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "paperId,title,abstract,year,publicationDate,venue,citationCount,externalIds,openAccessPdf"
S2_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY") or os.getenv("S2_API_KEY")
# with a key S2 allows 1 request/s; without one, stay well below the shared pool's limits
S2 = PoliteSource("s2", "Semantic Scholar", 1.1 if S2_KEY else 3.0, float(os.getenv("AGENTLAB_S2_MAX_WAIT", "300")), S2RateLimited)
S2.session.headers["User-Agent"] = "AgentLaboratory literature review (requests)"
if S2_KEY: S2.session.headers["x-api-key"] = S2_KEY
# open-access PDFs from publisher / repository hosts (one session for all hosts, 1 s apart)
OA = PoliteSource("oa", "Open-access PDF host", 1.0, float(os.getenv("AGENTLAB_OA_MAX_WAIT", "120")),
                  skip_after_give_up=False)
OA.session.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) AgentLaboratory literature review"
UNPAYWALL_EMAIL = os.getenv("AGENTLAB_UNPAYWALL_EMAIL")
UNPAYWALL = PoliteSource("unpaywall", "Unpaywall", 1.0, float(os.getenv("AGENTLAB_UNPAYWALL_MAX_WAIT", "120")))
# extracted full texts (any source but arXiv, which keeps its own cache) and the local-library index
PAPERS = PoliteSource("papers", "Paper text", 0, 0)
MAX_PDF_BYTES = 30 * 1024 * 1024
MIN_TEXT_CHARS = 500


# ---------------------------------------------------------------- paper IDs
PaperRef = namedtuple("PaperRef", "kind id")  # kind: "arxiv", "doi" or "s2"

_ARXIV_NEW = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
_ARXIV_OLD = re.compile(r"^[a-z][a-z\-]*(\.[A-Z]{2})?/\d{7}(v\d+)?$")
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")


def normalize_paper_id(text):
    """
    PaperRef for an arXiv ID (2309.02144, 2309.02144v1, arXiv:…, hep-th/9901001, an arxiv.org abs/pdf URL or the
    10.48550/arXiv.… DOI), a DOI (10.…, doi:…, a doi.org URL) or a Semantic Scholar ID (40 hex characters, CorpusId:N,
    a semanticscholar.org paper URL); None if the text is none of these.
    """
    if not text: return None
    t = text.strip().splitlines()[0].strip().strip("<>\"'`").rstrip(".,;)")
    t = re.sub(r"^(arxiv paper id|paper id|arxiv id)\s*:\s*", "", t, flags=re.I)
    m = re.match(r"^https?://(www\.)?(export\.)?arxiv\.org/(abs|pdf)/(.+?)(\.pdf)?/?$", t, re.I)
    if m: t = m.group(4)
    m = re.match(r"^https?://(dx\.)?doi\.org/(.+)$", t, re.I)
    if m: t = m.group(2)
    m = re.match(r"^https?://(www\.)?semanticscholar\.org/paper/(.+/)?([0-9a-f]{40})/?$", t, re.I)
    if m: return PaperRef("s2", m.group(3).lower())
    t = re.sub(r"^arxiv\s*:\s*", "", t, flags=re.I)
    m = re.match(r"^doi\s*:\s*(.+)$", t, re.I)
    if m: t = m.group(1).strip()
    if _ARXIV_NEW.match(t) or _ARXIV_OLD.match(t): return PaperRef("arxiv", t)
    if _DOI.match(t):
        m = re.match(r"^10\.48550/arxiv\.(.+)$", t, re.I)
        if m and (_ARXIV_NEW.match(m.group(1)) or _ARXIV_OLD.match(m.group(1))): return PaperRef("arxiv", m.group(1))
        return PaperRef("doi", t)
    if re.match(r"^[0-9a-f]{40}$", t, re.I): return PaperRef("s2", t.lower())
    m = re.match(r"^corpus\s*id\s*:\s*(\d+)$", t, re.I)
    if m: return PaperRef("s2", f"CorpusId:{m.group(1)}")
    return None


def paper_key(ref):
    """Identity of a paper for duplicate checks and caches: arXiv without its version, DOI lower-cased."""
    if ref.kind == "arxiv": return "arxiv:" + re.sub(r"v\d+$", "", ref.id)
    if ref.kind == "doi": return "doi:" + ref.id.lower()
    return "s2:" + ref.id


def s2_lookup_id(ref):
    if ref.kind == "arxiv": return "ARXIV:" + re.sub(r"v\d+$", "", ref.id)
    if ref.kind == "doi": return "DOI:" + ref.id
    return ref.id


# ---------------------------------------------------------------- Semantic Scholar
def s2_search(query, N, use_cache=True):
    """Raw S2 search results (list of paper dicts); S2RateLimited when out of backoff budget."""
    key = f"{query}|{N}"
    cached = S2.cache_read("search", key) if use_cache else None
    if cached is not None: return cached["data"]
    resp = S2.call(lambda: S2.get(f"{S2_API}/paper/search", params={"query": query, "limit": N, "fields": S2_FIELDS}),
                   f"search {query[:60]!r}")
    data = resp.json().get("data") or []
    S2.cache_write("search", key, {"query": query, "N": N, "data": data})
    return data


def s2_paper(ref, use_cache=True):
    """S2 metadata for a PaperRef, or None if S2 does not know it (cached either way)."""
    import requests
    lookup = s2_lookup_id(ref)
    cached = S2.cache_read("paper", lookup) if use_cache else None
    if cached is not None: return cached["paper"]
    try: paper = S2.call(lambda: S2.get(f"{S2_API}/paper/{lookup}", params={"fields": S2_FIELDS}), f"paper {lookup}").json()
    except requests.HTTPError as e:
        if e.response is None or e.response.status_code not in (400, 404): raise
        paper = None
    S2.cache_write("paper", lookup, {"lookup": lookup, "paper": paper})
    return paper


def oa_pdf_url(paper):
    pdf = (paper or {}).get("openAccessPdf") or {}
    return pdf.get("url") or None


def display_id(paper):
    """The ID an agent should use for a paper: arXiv ID, else DOI, else Semantic Scholar ID."""
    ext = paper.get("externalIds") or {}
    return ext.get("ArXiv") or ext.get("DOI") or paper.get("paperId")


def expected_full_text(paper):
    ext = paper.get("externalIds") or {}
    if ext.get("ArXiv"): return "arXiv"
    if oa_pdf_url(paper): return "open-access PDF"
    return "abstract only (unless found in the local library)"


def format_s2_paper(paper):
    date = paper.get("publicationDate") or paper.get("year") or "unknown"
    venue = paper.get("venue") or "unknown venue"
    return (f"Title: {paper.get('title')}\n"
            f"Summary: {paper.get('abstract') or '(no abstract available)'}\n"
            f"Publication Date: {date}\n"
            f"Venue: {venue}, citations: {paper.get('citationCount', 'unknown')}\n"
            f"Paper ID: {display_id(paper)}\n"
            f"Full text: {expected_full_text(paper)}\n")


# ---------------------------------------------------------------- PDFs and the local library
def pdf_to_text(data):
    """(text, pages) of a PDF given as bytes or a path, pages marked like the arXiv full text; ValueError if unreadable."""
    try:
        reader = PdfReader(io.BytesIO(data) if isinstance(data, bytes) else data)
        text = "".join(f"--- Page {_n} ---{_p.extract_text() or ''}\n" for _n, _p in enumerate(reader.pages, start=1))
    except Exception as e: raise ValueError(f"PDF text extraction failed: {type(e).__name__}: {e}") from e
    if len(re.sub(r"--- Page \d+ ---|\s", "", text)) < MIN_TEXT_CHARS:
        raise ValueError("PDF has almost no extractable text (scanned?)")
    return text, len(reader.pages)


def fetch_pdf(url, what):
    """Bytes of an open-access PDF; requests.HTTPError / ValueError when it is not a usable PDF."""
    def _get():
        resp = OA.get(url, stream=True, headers={"Accept": "application/pdf,*/*;q=0.8"})
        content = b""
        for chunk in resp.iter_content(1 << 16):
            content += chunk
            if len(content) > MAX_PDF_BYTES: raise ValueError(f"larger than {MAX_PDF_BYTES >> 20} MB")
        return content, resp.headers.get("Content-Type", "?")
    content, ctype = OA.call(_get, what)
    if not content.startswith(b"%PDF"): raise ValueError(f"not a PDF (Content-Type {ctype}, likely a landing page)")
    return content


def _norm_title(title):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).split())


def _squash(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


class LocalLibrary:
    """
    A folder of PDFs (YAML local-library), searched recursively. Each PDF is indexed once (cached by path, mtime and
    size) with the DOIs and arXiv IDs in its file name or first two pages, and its title (PDF metadata, else the first
    line of text). Lookup order: DOI, arXiv ID, then title similarity >= 0.92.
    """
    TITLE_MATCH = 0.92

    def __init__(self, folder):
        self.folder = os.path.abspath(os.path.expanduser(folder))
        if not os.path.isdir(self.folder): raise ValueError(f"local-library folder not found: {self.folder}")

    def _describe(self, path):
        entry = {"dois": [], "arxiv": [], "title": None}
        try:
            reader = PdfReader(path)
            text = " ".join((_p.extract_text() or "") for _p in reader.pages[:2])
            meta_title = (reader.metadata or {}).get("/Title")
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            return entry
        entry["dois"] = sorted({_d.rstrip(".,;)").lower() for _d in re.findall(r"\b(10\.\d{4,9}/[^\s\"<>]+)", text)})
        entry["arxiv"] = sorted(set(re.findall(r"arXiv:\s*(\d{4}\.\d{4,5})", text, re.I)))
        first_line = next((_l.strip() for _l in text.splitlines() if len(_l.strip()) >= 15), None)
        entry["title"] = str(meta_title).strip() if meta_title and len(str(meta_title).strip()) >= 10 else first_line
        return entry

    def index(self):
        """{path: entry} for every PDF in the folder, re-reading only new or changed files."""
        cached = PAPERS.cache_read("local_library", self.folder) or {}
        old, entries = cached.get("entries", {}), {}
        for root, _dirs, files in os.walk(self.folder):
            for name in sorted(files):
                if not name.lower().endswith(".pdf"): continue
                path = os.path.join(root, name)
                st = os.stat(path)
                prev = old.get(path)
                if prev and prev["mtime"] == st.st_mtime and prev["size"] == st.st_size: entries[path] = prev
                else: entries[path] = {"mtime": st.st_mtime, "size": st.st_size, **self._describe(path)}
        if entries != old: PAPERS.cache_write("local_library", self.folder, {"folder": self.folder, "entries": entries})
        return entries

    def find(self, doi=None, arxiv_id=None, title=None):
        """Path of the matching PDF, or None."""
        entries = self.index()
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id) if arxiv_id else None
        for path, e in entries.items():
            name = _squash(os.path.basename(path))
            if doi and (doi.lower() in e["dois"] or _squash(doi) in name): return path
            if arxiv_id and (arxiv_id in e["arxiv"] or _squash(arxiv_id) in name): return path
        if title:
            want = _norm_title(title)
            scored = [(difflib.SequenceMatcher(None, want, _norm_title(_e["title"])).ratio(), _p) for _p, _e in entries.items() if _e.get("title")]
            if scored and max(scored)[0] >= self.TITLE_MATCH: return max(scored)[1]
        return None


# ---------------------------------------------------------------- literature-review search
class PaperSearch:
    """
    SUMMARY / FULL_TEXT backend for the literature review: Semantic Scholar search with arXiv as fallback, and paper
    lookup by arXiv ID, DOI or Semantic Scholar ID.
    """
    def __init__(self, local_library=None):
        self.arxiv = ArxivSearch()
        self.local_library = LocalLibrary(local_library) if local_library else None
        self.last_search_source = None

    def find_papers_by_str(self, query, N=20, use_cache=True):
        """Formatted S2 results; arXiv results when S2 is rate-limited, fails or finds nothing (both limited: raises)."""
        query = self.arxiv._process_query(query.strip())
        try:
            papers = [_p for _p in s2_search(query, N, use_cache) if _p.get("paperId")]
            if papers:
                self.last_search_source = "s2"
                return "\n".join(format_s2_paper(_p) for _p in papers)
            reason = "no Semantic Scholar results"
        except SourceRateLimited as e: reason = f"Semantic Scholar unavailable: {e}"
        except Exception as e:
            reason = f"Semantic Scholar search failed: {type(e).__name__}: {e}"
            S2.log({"event": "error", "what": f"search {query[:60]!r}", "error": f"{type(e).__name__}: {e}"})
        reason = reason.rstrip(". ")
        print(f"SUMMARY {query[:60]!r}: {reason}; searching arXiv instead", flush=True)
        self.last_search_source = "arxiv"
        papers = self.arxiv.find_papers_by_str(query, N=N, use_cache=use_cache)
        if papers is None: return None
        return f"({reason}; these results come from arXiv)\n" + papers

    def fetch_paper(self, query, use_cache=True):
        """
        The best available text of a paper given by arXiv ID, DOI or Semantic Scholar ID:
        {"ref", "key", "source", "detail", "text", "pages", "title", "abstract", "tried"}. Sources in order: arXiv,
        S2's open-access PDF, Unpaywall, the local library, the abstract. ValueError if the ID is not recognized or
        nothing is found; a rate limit at one step only moves on to the next.
        """
        ref = normalize_paper_id(query)
        if ref is None: raise ValueError(f"{query.strip()[:80]!r} is not an arXiv ID, DOI or Semantic Scholar ID")
        key = paper_key(ref)
        if use_cache and (cached := PAPERS.cache_read("fulltext", key)) is not None: return {"ref": ref, **cached}
        tried, meta, have_meta = [], None, False

        def s2meta():
            nonlocal meta, have_meta
            if not have_meta:
                have_meta = True
                try: meta = s2_paper(ref, use_cache)
                except Exception as e: tried.append(f"Semantic Scholar lookup: {type(e).__name__}: {e}")
            return meta

        def done(source, detail, text, pages):
            m = meta or {}
            result = {"key": key, "source": source, "detail": detail, "text": text, "pages": pages,
                      "title": m.get("title"), "abstract": m.get("abstract"), "tried": tried}
            if source != "abstract only": PAPERS.cache_write("fulltext", key, result)
            return {"ref": ref, **result}

        # 1. arXiv (the ID itself, or the arXiv ID Semantic Scholar knows for a DOI / S2 ID)
        arxiv_id = ref.id if ref.kind == "arxiv" else ((s2meta() or {}).get("externalIds") or {}).get("ArXiv")
        if arxiv_id:
            try:
                text = self.arxiv.retrieve_full_paper_text(arxiv_id, MAX_LEN=None, use_cache=use_cache)
                if text == "EXTRACTION FAILED": raise ValueError("PDF text extraction failed")
                return done("arXiv", arxiv_id, text, text.count("--- Page "))
            except Exception as e: tried.append(f"arXiv {arxiv_id}: {type(e).__name__}: {e}")
        # 2. the open-access PDF Semantic Scholar lists (an arxiv.org link was covered above)
        url = oa_pdf_url(s2meta())
        if url and "arxiv.org" not in url:
            text = self._pdf_from_url(url, tried)
            if text: return done("open-access PDF", url, *text)
        # 3. Unpaywall, by DOI
        doi = ref.id if ref.kind == "doi" else ((meta or {}).get("externalIds") or {}).get("DOI")
        if doi and UNPAYWALL_EMAIL:
            try:
                url = self._unpaywall_pdf_url(doi, use_cache)
                if url and "arxiv.org" not in url:
                    text = self._pdf_from_url(url, tried)
                    if text: return done("Unpaywall", url, *text)
                elif not url: tried.append(f"Unpaywall: no open-access PDF for {doi}")
            except Exception as e: tried.append(f"Unpaywall {doi}: {type(e).__name__}: {e}")
        # 4. the local PDF library
        if self.local_library is not None:
            try:
                path = self.local_library.find(doi=doi, arxiv_id=arxiv_id, title=(meta or {}).get("title"))
                if path: return done("local library", path, *pdf_to_text(path))
                tried.append("local library: no matching PDF")
            except Exception as e: tried.append(f"local library: {type(e).__name__}: {e}")
        # 5. the abstract
        if meta and meta.get("abstract"):
            return done("abstract only", "Semantic Scholar", f"Title: {meta.get('title')}\nAbstract: {meta['abstract']}\n", 0)
        raise ValueError(f"no text found for {query.strip()[:80]!r} ({'; '.join(tried) or 'unknown to Semantic Scholar'})")

    def _pdf_from_url(self, url, tried):
        """(text, pages) of a PDF URL, or None (reason added to tried). Unusable URLs are remembered, not refetched."""
        if PAPERS.cache_read("bad_pdf_url", url) is not None:
            tried.append(f"{url}: unusable earlier")
            return None
        try: return pdf_to_text(fetch_pdf(url, f"PDF {url[:80]}"))
        except SourceRateLimited as e: tried.append(f"{url}: {e}")
        except (requests.HTTPError, ValueError) as e:
            tried.append(f"{url}: {e}")
            PAPERS.cache_write("bad_pdf_url", url, {"url": url, "error": str(e)})
        except Exception as e: tried.append(f"{url}: {type(e).__name__}: {e}")
        return None

    def _unpaywall_pdf_url(self, doi, use_cache=True):
        cached = UNPAYWALL.cache_read("doi", doi.lower()) if use_cache else None
        if cached is None:
            try: record = UNPAYWALL.call(lambda: UNPAYWALL.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": UNPAYWALL_EMAIL}),
                                         f"DOI {doi}").json()
            except requests.HTTPError as e:
                if e.response is None or e.response.status_code != 404: raise
                record = {}
            cached = {"doi": doi, "record": record}
            UNPAYWALL.cache_write("doi", doi.lower(), cached)
        record = cached["record"] or {}
        locations = [record.get("best_oa_location") or {}] + (record.get("oa_locations") or [])
        return next((_l.get("url_for_pdf") for _l in locations if _l.get("url_for_pdf")), None)

    def retrieve_full_paper_text(self, query, MAX_LEN=50000, use_cache=True):
        """FULL_TEXT: the paper's text headed by its source, or a readable reason when nothing is available."""
        try: paper = self.fetch_paper(query, use_cache)
        except ValueError as e: return f"FULL_TEXT unavailable: {e}"
        self.last_fetch = paper
        return f"[Full text source: {paper['source']} ({paper['detail']})]\n" + paper["text"][:MAX_LEN]
