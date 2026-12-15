"""Transparent source-reliability prior per domain (0..1).

This is a hand-written, documented prior, NOT a learned model: IFCN-signatory fact-checkers
and wire services get high scores, unknown domains 0.5, social media / user content low.
Teams should review the list; it is a heuristic feature for fusion only.
"""
from __future__ import annotations

from urllib.parse import urlparse

from ..data.xfact import FACTCHECK_DOMAINS

HIGH = {"reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "thehindu.com", "indianexpress.com", "pib.gov.in",
        "who.int", "gov.in", "nic.in", "aljazeera.com", "theguardian.com", "nytimes.com", "ndtv.com", "un.org"}
HIGH_SUFFIX = ("wikipedia.org", "britannica.com", "nasa.gov", "isro.gov.in", "cdc.gov", "nih.gov", "nature.com", "science.org",
               ".gov", ".edu", ".ac.in", ".ac.uk")
LOW_EXTRA = {"grokipedia.com", "quora.com", "medium.com", "substack.com"}
FACTCHECK_PATH = ("factcheck", "fact-check", "fact_check", "fact-checked")
LOW = {"facebook.com", "twitter.com", "x.com", "instagram.com", "tiktok.com", "youtube.com", "whatsapp.com",
       "t.me", "telegram.me", "reddit.com", "pinterest.com", "blogspot.com", "wordpress.com", "sharechat.com", "koo.in"}


def domain_of(url_or_name: str) -> str:
    s = (url_or_name or "").lower().strip()
    if "://" in s:
        s = urlparse(s).netloc
    return s[4:] if s.startswith("www.") else s


def reliability(url_or_name: str) -> float:
    d = domain_of(url_or_name)
    if not d:
        return 0.5
    if any(fc in d or fc in (url_or_name or "").lower() for fc in FACTCHECK_DOMAINS):
        return 0.95
    if any(k in (url_or_name or "").lower() for k in FACTCHECK_PATH):  # a fact-check article on a news site
        return 0.95
    if any(d == l or d.endswith("." + l) for l in LOW_EXTRA):
        return 0.25
    if any(d == h or d.endswith("." + h) for h in HIGH) or any(d.endswith(h) for h in HIGH_SUFFIX):
        return 0.85
    if any(d == l or d.endswith("." + l) for l in LOW):
        return 0.25
    return 0.5
