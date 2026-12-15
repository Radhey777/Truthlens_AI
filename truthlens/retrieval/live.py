"""Live evidence: Google Fact Check Tools API (ClaimReview) + optional web search.

API key is read from env / Colab Secrets as GOOGLE_FACTCHECK_API_KEY. Never hard-code it.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

import requests

from ..schemas import EvidenceItem
from ..utils import LOG, get_secret

FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

REFUTE_WORDS = re.compile(
    r"\b(false|fake|misleading|incorrect|wrong|fabricated|baseless|altered|edited|doctored|"
    r"out of context|old|no evidence|unproven|manipulated|satire|scam|hoax|"
    r"झूठ|भ्रामक|फर्जी|गलत|फेक)\b",
    re.I,
)
SUPPORT_WORDS = re.compile(r"\b(true|correct|accurate|mostly true|सच|सही)\b", re.I)


CONTEXT_WORDS = re.compile(r"(misleading|partly true|half true|out of context|missing context|old (photo|video|image)|misattributed|"
                           r"wrong context|false context|भ्रामक|पुराना)", re.I)


def is_context_rating(rating: str | None) -> bool:
    """ClaimReview ratings that mean 'real media, wrong context' (-> Misleading rather than Contradicted)."""
    return bool(rating and CONTEXT_WORDS.search(rating))


def rating_to_score(rating: str | None) -> float | None:
    """Map a ClaimReview textual rating to P(refuted) in [0,1]; None if not interpretable."""
    if not rating:
        return None
    r = rating.lower()
    if "partly" in r or "half" in r or "mixture" in r or "missing context" in r:
        return 0.7
    if REFUTE_WORDS.search(r):
        return 1.0
    if SUPPORT_WORDS.search(r):
        return 0.0
    return None


def factcheck_search(query: str, language: str | None = None, max_results: int = 10, timeout: float = 15) -> list[EvidenceItem]:
    key = get_secret("GOOGLE_FACTCHECK_API_KEY")
    if not key:
        LOG.debug("GOOGLE_FACTCHECK_API_KEY not set; skipping live fact-check retrieval")
        return []
    params = {"query": query[:500], "key": key, "pageSize": max_results}
    if language in ("en", "hi", "bn"):
        params["languageCode"] = language
    try:
        r = requests.get(FACTCHECK_URL, params=params, timeout=timeout)
        r.raise_for_status()
    except requests.RequestException as e:
        LOG.warning("Fact Check API error: %s", e)
        return []
    out = []
    for c in r.json().get("claims", []):
        for rev in c.get("claimReview", []):
            pub = (rev.get("publisher") or {})
            text = f"Claim: {c.get('text','')} | Rating: {rev.get('textualRating','')} | {rev.get('title','')}"
            out.append(
                EvidenceItem(
                    text=text.strip(),
                    source=pub.get("name") or pub.get("site") or urlparse(rev.get("url", "")).netloc,
                    url=rev.get("url", ""),
                    date=(rev.get("reviewDate") or c.get("claimDate") or "")[:10] or None,
                    origin="factcheck_api",
                    rating=rev.get("textualRating"),
                    meta={"claimant": c.get("claimant"), "claim_date": c.get("claimDate"), "language": rev.get("languageCode")},
                )
            )
    return out


def web_search(query: str, max_results: int = 8, region: str = "in-en", deadline: float = 12.0) -> list[EvidenceItem]:
    """Open-web search via the `ddgs` metasearch package (no API key needed).

    Search engines sometimes return nothing or empty rows (rate limits), so we retry with other backends
    in parallel and keep the first one that gives at least 3 usable results (hard deadline).
    """
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            LOG.warning("web search unavailable: pip install ddgs")
            return []
    import concurrent.futures as cf

    def one(backend):
        try:
            got = DDGS(timeout=8).text(query, region=region, max_results=max_results, backend=backend)
        except TypeError:  # old duckduckgo_search without `backend`
            got = DDGS().text(query, region=region, max_results=max_results)
        except Exception as e:  # network / rate limit / no results
            LOG.info("web search (%s) failed: %s", backend, e)
            got = []
        return [r for r in (got or []) if r.get("href") and (r.get("body") or r.get("title"))]

    rows = []
    pool = cf.ThreadPoolExecutor(max_workers=4)
    futs = [pool.submit(one, b) for b in ("auto", "yahoo", "bing", "google")]
    try:
        for f in cf.as_completed(futs, timeout=deadline):
            got = f.result()
            if len(got) > len(rows):
                rows = got
            if len(rows) >= 3:
                break
    except cf.TimeoutError:
        LOG.warning("web search: deadline of %ss reached", deadline)
    pool.shutdown(wait=False, cancel_futures=True)
    return [EvidenceItem(text=f"{r.get('title', '')}. {r.get('body', '')}", source=urlparse(r.get("href", "")).netloc.removeprefix("www."),
                         url=r.get("href", ""), date=_date_from_text(r.get("body", "")), origin="web") for r in rows]


def _date_from_text(t: str) -> str | None:
    m = re.search(r"\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", t or "")
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return None


def web_search_claim(claim: str, max_results: int = 8, deadline: float = 8.0) -> list[EvidenceItem]:
    """Search the claim itself and "<claim> fact check" in parallel. The second query brings professional
    fact-checks and debunks, which a plain search for a false claim often misses (it returns pages that repeat it)."""
    import concurrent.futures as cf

    queries = [claim, f"{claim} fact check"]
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(lambda q: web_search(q, max_results=max_results, deadline=deadline), queries))
    seen, out = set(), []
    for rows in results:
        for e in rows:
            if e.url not in seen:
                seen.add(e.url)
                out.append(e)
    return out
