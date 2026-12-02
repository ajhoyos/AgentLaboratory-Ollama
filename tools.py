from utils import *

import os
import time
import arxiv
import io, sys
import threading
import traceback
import requests
import matplotlib
import numpy as np
import multiprocessing
from pypdf import PdfReader
from datasets import load_dataset
from psutil._common import bytes2human
from datasets import load_dataset_builder, get_dataset_config_names
from huggingface_hub import HfApi
from semanticscholar import SemanticScholar
from sklearn.metrics.pairwise import linear_kernel
from sklearn.feature_extraction.text import TfidfVectorizer



def dataset_builder_info(ds_id):
    """
    Builder info for a Hub dataset with datasets>=4 / huggingface_hub>=1, which reject the legacy un-namespaced ids
    in the search index (e.g. 'gsm8k'): resolve them to the current repo id ('openai/gsm8k'), and pick the first
    config when the dataset requires one. There is no trust_remote_code anymore; script-only datasets raise.
    """
    if "/" not in ds_id: ds_id = HfApi().dataset_info(ds_id).id
    try: return load_dataset_builder(ds_id).info
    except ValueError as e:
        if "Config name is missing" not in str(e): raise
        return load_dataset_builder(ds_id, get_dataset_config_names(ds_id)[0]).info


class HFDataSearch:
    def __init__(self, like_thr=3, dwn_thr=50) -> None:
        """
        Class for finding relevant huggingface datasets
        :param like_thr:
        :param dwn_thr:
        """
        self.dwn_thr = dwn_thr
        self.like_thr = like_thr
        self.ds = load_dataset("nkasmanoff/huggingface-datasets")["train"]

        # Initialize lists to collect filtered data
        filtered_indices = []
        filtered_descriptions = []
        filtered_likes = []
        filtered_downloads = []

        # Iterate over the dataset and filter based on criteria
        for idx, item in enumerate(self.ds):
            # Get likes and downloads, handling None values
            likes = int(item['likes']) if item['likes'] is not None else 0
            downloads = int(item['downloads']) if item['downloads'] is not None else 0

            # Check if likes and downloads meet the thresholds
            if likes >= self.like_thr and downloads >= self.dwn_thr:
                # Check if the description is a non-empty string
                description = item['description']
                if isinstance(description, str) and description.strip():
                    # Collect the data
                    filtered_indices.append(idx)
                    filtered_descriptions.append(description)
                    filtered_likes.append(likes)
                    filtered_downloads.append(downloads)

        # Check if any datasets meet all criteria
        if not filtered_indices:
            print("No datasets meet the specified criteria.")
            self.ds = []
            self.descriptions = []
            self.likes_norm = []
            self.downloads_norm = []
            self.description_vectors = None
            return  # Exit the constructor

        # Filter the datasets using the collected indices
        self.ds = self.ds.select(filtered_indices)

        # Update descriptions, likes, and downloads
        self.descriptions = filtered_descriptions
        self.likes = np.array(filtered_likes)
        self.downloads = np.array(filtered_downloads)

        # Normalize likes and downloads
        self.likes_norm = self._normalize(self.likes)
        self.downloads_norm = self._normalize(self.downloads)

        # Vectorize the descriptions
        self.vectorizer = TfidfVectorizer()
        self.description_vectors = self.vectorizer.fit_transform(self.descriptions)

    def _normalize(self, arr):
        min_val = arr.min()
        max_val = arr.max()
        if max_val - min_val == 0:
            return np.zeros_like(arr, dtype=float)
        return (arr - min_val) / (max_val - min_val)

    def retrieve_ds(self, query, N=10, sim_w=1.0, like_w=0.0, dwn_w=0.0):
        """
        Retrieves the top N datasets matching the query, weighted by likes and downloads.
        :param query: The search query string.
        :param N: The number of results to return.
        :param sim_w: Weight for cosine similarity.
        :param like_w: Weight for likes.
        :param dwn_w: Weight for downloads.
        :return: List of top N dataset items.
        """
        if not self.ds or self.description_vectors is None:
            print("No datasets available to search.")
            return []

        query_vector = self.vectorizer.transform([query])
        cosine_similarities = linear_kernel(query_vector, self.description_vectors).flatten()
        # Normalize cosine similarities
        cosine_similarities_norm = self._normalize(cosine_similarities)
        # Compute final scores
        final_scores = (
                sim_w * cosine_similarities_norm +
                like_w * self.likes_norm +
                dwn_w * self.downloads_norm
        )
        # Get top N indices
        top_indices = final_scores.argsort()[-N:][::-1]
        # Convert indices to Python ints
        top_indices = [int(i) for i in top_indices]
        top_datasets = [self.ds[i] for i in top_indices]
        # check if dataset has a test & train set
        has_test_set = list()
        has_train_set = list()
        ds_size_info = list()
        for i in top_indices:
            try:
                dbuilder = dataset_builder_info(self.ds[i]["id"])
            except Exception as e:
                has_test_set.append(False)
                has_train_set.append(False)
                ds_size_info.append((None, None, None, None))
                continue

            if dbuilder.splits is None:
                has_test_set.append(False)
                has_train_set.append(False)
                ds_size_info.append((None, None, None, None))
                continue
            # Print number of examples for
            has_test, has_train = "test" in dbuilder.splits, "train" in dbuilder.splits
            has_test_set.append(has_test)
            has_train_set.append(has_train)
            test_dwn_size, test_elem_size = None, None
            train_dwn_size, train_elem_size = None, None
            if has_test:
                test_dwn_size = bytes2human(dbuilder.splits["test"].num_bytes)
                test_elem_size = dbuilder.splits["test"].num_examples
            if has_train:
                train_dwn_size = bytes2human(dbuilder.splits["train"].num_bytes)
                train_elem_size = dbuilder.splits["train"].num_examples
            ds_size_info.append((test_dwn_size, test_elem_size, train_dwn_size, train_elem_size))
        for _i in range(len(top_datasets)):
            top_datasets[_i]["has_test_set"] = has_test_set[_i]
            top_datasets[_i]["has_train_set"] = has_train_set[_i]
            top_datasets[_i]["test_download_size"] = ds_size_info[_i][0]
            top_datasets[_i]["test_element_size"] = ds_size_info[_i][1]
            top_datasets[_i]["train_download_size"] = ds_size_info[_i][2]
            top_datasets[_i]["train_element_size"] = ds_size_info[_i][3]
        return top_datasets

    def results_str(self, results):
        """
        Provide results as list of results in human-readable format.
        :param results: (list(dict)) list of results from search
        :return: (list(str)) list of results in human-readable format
        """
        result_strs = list()
        for result in results:
            res_str = f"Dataset ID: {result['id']}\n"
            res_str += f"Description: {result['description']}\n"
            res_str += f"Likes: {result['likes']}\n"
            res_str += f"Downloads: {result['downloads']}\n"
            res_str += f"Has Testing Set: {result['has_test_set']}\n"
            res_str += f"Has Training Set: {result['has_train_set']}\n"
            res_str += f"Test Download Size: {result['test_download_size']}\n"
            res_str += f"Test Dataset Size: {result['test_element_size']}\n"
            res_str += f"Train Download Size: {result['train_download_size']}\n"
            res_str += f"Train Dataset Size: {result['train_element_size']}\n"
            result_strs.append(res_str)
        return result_strs


class SemanticScholarSearch:
    def __init__(self):
        self.sch_engine = SemanticScholar(retry=False)

    def find_papers_by_str(self, query, N=10):
        paper_sums = list()
        results = self.sch_engine.search_paper(query, limit=N, min_citation_count=3, open_access_pdf=True)
        for _i in range(len(results)):
            paper_sum = f'Title: {results[_i].title}\n'
            paper_sum += f'Abstract: {results[_i].abstract}\n'
            paper_sum += f'Citations: {results[_i].citationCount}\n'
            paper_sum += f'Release Date: year {results[_i].publicationDate.year}, month {results[_i].publicationDate.month}, day {results[_i].publicationDate.day}\n'
            paper_sum += f'Venue: {results[_i].venue}\n'
            paper_sum += f'Paper ID: {results[_i].externalIds["DOI"]}\n'
            paper_sums.append(paper_sum)
        return paper_sums

    def retrieve_full_paper_text(self, query):
        pass


# ---------------------------------------------------------------- polite access to external paper sources
# Each source (arXiv, Semantic Scholar, Unpaywall, open-access PDF hosts) has one paced session: requests go out one
# at a time, at least min_interval seconds after the previous one finished. 429/503 (and other transient 5xx,
# timeouts, dropped connections) get a bounded exponential backoff with one budget per lookup; when it runs out the
# source's RateLimited error is raised, and callers must not retry it. After a give-up the source is skipped for the
# rest of the run: later lookups raise the same error at once, without a request (cache hits still work, since callers
# read the cache first); reset_sources() lifts that, e.g. between independent repeats. Results are cached on disk under
# results/cache/<source>/, and backoff, give-up and skip events go to $AGENTLAB_SOURCES_LOG.

# answers worth waiting out with the same backoff as a rate limit (429) or "busy" (503)
TRANSIENT_STATUS = (429, 500, 502, 503, 504)
# backoff: Retry-After if given (at least 10 s), else 10, 20, 40 ... s (each wait at most 120 s)
BACKOFF_BASE, BACKOFF_MAX = 10.0, 120.0
CACHE_ROOT = os.getenv("AGENTLAB_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "cache"))


class SourceBusy(Exception):
    """A source answered 429/503 (or another transient 5xx), or the request timed out or lost its connection."""
    def __init__(self, status, retry_after, url):
        super().__init__(f"HTTP {status} for {url}")
        self.status, self.retry_after, self.url = status, retry_after, url


ArxivBusy = SourceBusy


class SourceRateLimited(RuntimeError):
    """A source kept answering 429/503 (or timing out) until the backoff budget ran out. Callers must not retry it."""


class ArxivRateLimited(SourceRateLimited):
    """arXiv kept answering 429/503 (or timing out) until the backoff budget ran out."""


class S2RateLimited(SourceRateLimited):
    """Semantic Scholar kept answering 429/503 (or timing out) until the backoff budget ran out."""


def _parse_retry_after(value):
    """Retry-After header (seconds or an HTTP date) -> seconds, or None."""
    if not value: return None
    try: return max(0.0, float(value))
    except ValueError: pass
    try:
        from email.utils import parsedate_to_datetime
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except Exception: return None


def _busy_label(status):
    return f"HTTP {status}" if isinstance(status, int) else str(status)


class _PoliteSession(requests.Session):
    """requests.Session paced by its source; transient answers raise SourceBusy."""
    def __init__(self, source):
        super().__init__()
        self.source = source

    def request(self, method, url, **kwargs):
        src = self.source
        kwargs.setdefault("timeout", 60)
        with src.lock:
            wait = src.last_done + src.min_interval - time.time()
            if wait > 0: time.sleep(wait)
            try:
                src.stats["requests"] += 1
                resp = super().request(method, url, **kwargs)
            except (requests.Timeout, requests.ConnectionError) as e:
                raise SourceBusy(type(e).__name__, None, url) from e
            finally: src.last_done = time.time()
        if resp.status_code in TRANSIENT_STATUS:
            raise SourceBusy(resp.status_code, _parse_retry_after(resp.headers.get("Retry-After")), url)
        return resp


_SOURCES = []


def reset_sources():
    """Lift the skip-after-give-up state of every source (each run_lit_review.py repeat starts like a new run)."""
    for _s in _SOURCES: _s.reset()


class PoliteSource:
    """
    One external source: a paced session, bounded backoff, a disk cache and an event log. With skip_after_give_up
    (the default), once a lookup runs out of backoff budget every later call() raises at once until reset().
    """
    def __init__(self, name, label, min_interval, max_wait, rate_limited=SourceRateLimited, cache_dir=None,
                 skip_after_give_up=True):
        self.name, self.label = name, label
        self.min_interval, self.max_wait, self.rate_limited = min_interval, max_wait, rate_limited
        self.cache_dir = cache_dir or os.path.join(CACHE_ROOT, name)
        self.stats = {"requests": 0, "cache_hits": 0, "busy_retries": 0, "skipped": 0}
        self.lock, self.last_done = threading.Lock(), 0.0
        self.session = _PoliteSession(self)
        self.skip_after_give_up = skip_after_give_up
        self.gave_up = None  # (time, what) of the give-up that disabled the source
        _SOURCES.append(self)

    def reset(self):
        """Forget an earlier give-up, so the next call() reaches the source again."""
        self.gave_up = None

    def log(self, record):
        """Append one event to $AGENTLAB_SOURCES_LOG (JSONL) with the time, source and $AGENTLAB_PHASE; no-op when unset."""
        path = os.getenv("AGENTLAB_SOURCES_LOG")
        if not path: return
        import json
        try:
            with open(path, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": self.name,
                                    "phase": os.getenv("AGENTLAB_PHASE"), **record}) + "\n")
        except OSError as e: print(f"Could not write sources log {path}: {e}")

    def call(self, fn, what):
        """
        Run fn(), retrying only on SourceBusy with bounded exponential backoff; raise self.rate_limited when out of
        budget, and at once (fn not run) when the source already gave up in this run.
        """
        if self.skip_after_give_up and self.gave_up:
            self.stats["skipped"] += 1
            self.log({"event": "skipped", "what": what, "gave_up_on": self.gave_up[1]})
            raise self.rate_limited(f"{self.label} skipped {what}: it gave up on {self.gave_up[1]} at {self.gave_up[0]} "
                                    f"and is not contacted again in this run")
        waited, attempt = 0.0, 0
        while True:
            try: return fn()
            except SourceBusy as e:
                # a Retry-After under 10 s (arXiv sends 0 with 503) is treated as 10 s
                delay = max(e.retry_after, BACKOFF_BASE) if e.retry_after is not None else min(BACKOFF_BASE * 2 ** attempt, BACKOFF_MAX)
                attempt += 1
                if waited + delay > self.max_wait:
                    self.log({"event": "gave_up", "what": what, "status": _busy_label(e.status), "tries": attempt,
                              "waited": round(waited, 1)})
                    if self.skip_after_give_up:
                        self.gave_up = (time.strftime("%H:%M:%S"), what)
                        print(f"{self.label} gave up on {what}; skipping {self.label} for the rest of the run", flush=True)
                    raise self.rate_limited(
                        f"{self.label} rate-limited {what} ({_busy_label(e.status)} after {attempt} tries, waited {waited:.0f} s "
                        f"of a {self.max_wait:.0f} s cap; next wait would be {delay:.0f} s). Try again later.") from e
                print(f"{self.label} {_busy_label(e.status)} for {what}; waiting {delay:.0f} s"
                      f"{' (Retry-After)' if e.retry_after is not None else ''} before retry {attempt}", flush=True)
                self.log({"event": "wait", "what": what, "status": _busy_label(e.status), "retry": attempt,
                          "seconds": round(delay, 1)})
                time.sleep(delay)
                waited += delay
                self.stats["busy_retries"] += 1

    def get(self, url, **kwargs):
        """GET through the paced session; the 200 response (anything else raises requests.HTTPError)."""
        resp = self.session.get(url, **kwargs)
        if resp.status_code != 200:
            raise requests.HTTPError(f"{self.label} HTTP {resp.status_code} for {url}", response=resp)
        return resp

    def cache_path(self, kind, key):
        """search results are keyed by a hash of the query; other kinds by the (sanitized) ID."""
        import hashlib, re
        if kind == "search": name = hashlib.sha256(key.encode()).hexdigest()[:16]
        else:
            name = re.sub(r"[^A-Za-z0-9._-]", "_", key)
            if len(name) > 120: name = name[:80] + "_" + hashlib.sha256(key.encode()).hexdigest()[:16]
        return os.path.join(self.cache_dir, kind, name + ".json")

    def cache_read(self, kind, key):
        """The cached record, or None if missing or unreadable (then it is refetched)."""
        import json
        try:
            with open(self.cache_path(kind, key)) as f: record = json.load(f)
        except (OSError, ValueError): return None
        self.stats["cache_hits"] += 1
        return record

    def cache_write(self, kind, key, record):
        import json
        path = self.cache_path(kind, key)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w") as f: json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}, f)
            os.replace(tmp, path)
        except OSError as e: print(f"Could not write {self.label} cache {path}: {e}")


# arXiv: API searches and PDF downloads share one session, at least 3 s apart; 10 min backoff budget per lookup
ARXIV = PoliteSource("arxiv", "arXiv", 3.0, float(os.getenv("AGENTLAB_ARXIV_MAX_WAIT", "600")), ArxivRateLimited,
                     cache_dir=os.getenv("AGENTLAB_ARXIV_CACHE_DIR"))
# request / cache-hit / retry counters (smoke_tools.py)
ARXIV_STATS = ARXIV.stats

# One client for the whole process. num_retries=0: retries happen in ARXIV.call, not hidden inside arxiv.py.
# _session is private in arxiv==2.1.3 (pinned in requirements-local.txt); the client fetches all pages through it.
_ARXIV_CLIENT = arxiv.Client(delay_seconds=ARXIV.min_interval, num_retries=0)
_ARXIV_CLIENT._session = ARXIV.session


def _arxiv_call(fn, what): return ARXIV.call(fn, what)
def _arxiv_get(url): return ARXIV.get(url, headers={"user-agent": "arxiv.py/2.1.3"}).content
def _arxiv_cache_read(kind, key): return ARXIV.cache_read(kind, key)
def _arxiv_cache_write(kind, key, record): ARXIV.cache_write(kind, key, record)


class ArxivSearch:
    def __init__(self):
        # the process-wide paced client
        self.sch_engine = _ARXIV_CLIENT
        
    def _process_query(self, query: str) -> str:
        """Process query string to fit within MAX_QUERY_LENGTH while preserving as much information as possible"""
        MAX_QUERY_LENGTH = 300
        
        if len(query) <= MAX_QUERY_LENGTH:
            return query
        
        # Split into words
        words = query.split()
        processed_query = []
        current_length = 0
        
        # Add words while staying under the limit
        # Account for spaces between words
        for word in words:
            # +1 for the space that will be added between words
            if current_length + len(word) + 1 <= MAX_QUERY_LENGTH:
                processed_query.append(word)
                current_length += len(word) + 1
            else:
                break
            
        return ' '.join(processed_query)
    
    def find_papers_by_str(self, query, N=20, use_cache=True):
        processed_query = self._process_query(query)
        cache_key = f"{processed_query}|{N}"
        cached = _arxiv_cache_read("search", cache_key) if use_cache else None
        if cached is not None: return cached["result"]
        search = arxiv.Search(query="abs:" + processed_query, max_results=N, sort_by=arxiv.SortCriterion.Relevance)
        # one backoff budget per search: ArxivRateLimited propagates and is never retried by a caller; any other
        # error (malformed feed, 4xx) is logged and gives None, without a retry
        try:
            results = _arxiv_call(lambda: list(self.sch_engine.results(search)), f"search {processed_query[:60]!r}")
        except ArxivRateLimited: raise
        except Exception as e:
            print(f"arXiv search {processed_query[:60]!r} failed: {type(e).__name__}: {e}", flush=True)
            ARXIV.log({"event": "error", "what": f"search {processed_query[:60]!r}", "error": f"{type(e).__name__}: {e}"})
            return None
        paper_sums = list()
        for r in results:
            paperid = r.pdf_url.split("/")[-1]
            pubdate = str(r.published).split(" ")[0]
            paper_sum = f"Title: {r.title}\n"
            paper_sum += f"Summary: {r.summary}\n"
            paper_sum += f"Publication Date: {pubdate}\n"
            #paper_sum += f"Categories: {' '.join(r.categories)}\n"
            paper_sum += f"arXiv paper ID: {paperid}\n"
            paper_sums.append(paper_sum)
        result = "\n".join(paper_sums)
        _arxiv_cache_write("search", cache_key, {"query": processed_query, "N": N, "result": result})
        return result

    def retrieve_full_paper_text(self, query, MAX_LEN=50000, use_cache=True):
        pdf_text = str()
        paper_id = query.strip()
        cached = _arxiv_cache_read("fulltext", paper_id) if use_cache else None
        if cached is not None: return cached["text"][:MAX_LEN]
        # one request: the PDF by ID (no metadata query), read in memory
        try: content = _arxiv_call(lambda: _arxiv_get(f"https://arxiv.org/pdf/{paper_id}"), f"PDF {paper_id}")
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                raise ValueError(f"arXiv paper {paper_id} not found (HTTP 404)") from e
            raise
        reader = PdfReader(io.BytesIO(content))
        # Iterate over all the pages
        for page_number, page in enumerate(reader.pages, start=1):
            # Extract text from the page
            try:
                text = page.extract_text()
            except Exception as e:
                return "EXTRACTION FAILED"

            # Do something with the text (e.g., print it)
            pdf_text += f"--- Page {page_number} ---"
            pdf_text += text
            pdf_text += "\n"
        # the full text is cached; MAX_LEN applies on return
        _arxiv_cache_write("fulltext", paper_id, {"id": paper_id, "pages": len(reader.pages), "text": pdf_text})
        return pdf_text[:MAX_LEN]


# Set the non-interactive backend early in the module
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def worker_run_code(code_str, output_queue):
    output_capture = io.StringIO()
    sys.stdout = output_capture
    try:
        # Create a globals dictionary with __name__ set to "__main__"
        globals_dict = {"__name__": "__main__"}
        exec(code_str, globals_dict)
    except Exception as e:
        output_capture.write(f"[CODE EXECUTION ERROR]: {str(e)}\n")
        traceback.print_exc(file=output_capture)
    finally:
        sys.stdout = sys.__stdout__
    output_queue.put(output_capture.getvalue())

def execute_code(code_str, timeout=600, MAX_LEN=1000):
    #code_str = code_str.replace("\\n", "\n")
    code_str = "from utils import *\n" + code_str
    if "load_dataset('pubmed" in code_str:
        return "[CODE EXECUTION ERROR] pubmed Download took way too long. Program terminated"
    if "exit(" in code_str:
        return "[CODE EXECUTION ERROR] The exit() command is not allowed you must remove this."
    output_queue = multiprocessing.Queue()
    proc = multiprocessing.Process(target=worker_run_code, args=(code_str, output_queue))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()  # Forcefully kill the process
        proc.join()
        return (f"[CODE EXECUTION ERROR]: Code execution exceeded the timeout limit of {timeout} seconds. "
                "You must reduce the time complexity of your code.")
    else:
        if not output_queue.empty(): output = output_queue.get()
        else: output = ""
        return output
