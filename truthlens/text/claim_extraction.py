"""Claim + structured context extraction: {claim, claimed_date, claimed_location, claimed_event, entities}.

Primary path: local Ollama LLM with a JSON-mode prompt.
Fallback path (no LLM): regex date extraction + capitalised-span entities, so the
pipeline is testable on CPU and the LLM's contribution can be ablated.
"""
from __future__ import annotations

import re

from .. import llm
from ..schemas import ClaimContext
from .langid import detect_language
from .normalize import normalize_text

EXTRACT_PROMPT = """You extract fact-checkable context from a social media post. The post may be in English, Hindi, or Hindi-English code-mixed text.
Return ONLY a JSON object with these keys:
  "claim": one sentence in English stating the main factual claim (translate if needed),
  "claimed_date": the date/year the post says the event or media is from (e.g. "2025", "2025-03-14"), or null,
  "claimed_location": the place the post says it happened, or null,
  "claimed_event": short description of the event the post says is shown, or null,
  "entities": list of named people/organisations/places mentioned.
Do not guess: use null when the post does not state something. Relative words like "today" or "yesterday" -> use the post date if given, else null.
{post_date_line}
Post: \"\"\"{text}\"\"\"
JSON:"""

MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
HI_MONTHS = "जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर"
DATE_PATTERNS = [
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b"),
    re.compile(rf"\b(\d{{1,2}})\s+({MONTHS})\.?,?\s+(\d{{4}})\b", re.I),
    re.compile(rf"\b({MONTHS})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I),
    re.compile(rf"\b({MONTHS})\.?,?\s+(\d{{4}})\b", re.I),
    re.compile(rf"(\d{{1,2}})?\s*({HI_MONTHS})\s*(\d{{4}})"),
    re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)"),
]
CAP_SPAN = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\b")
STOP_CAPS = {"The", "This", "That", "A", "An", "In", "On", "At", "Viral", "Video", "Photo", "Image", "Breaking", "Watch", "Today", "Yesterday"}
LOC_PREP = re.compile(r"\b(?:in|at|from|near)\s+([A-Z][a-zA-Z]+(?:[\s,]+[A-Z][a-zA-Z]+){0,2})")
HI_LOC = re.compile(r"([ऀ-ॿ]+)\s+(?:में|के पास)")


def extract_dates(text: str) -> list[str]:
    out = []
    for pat in DATE_PATTERNS:
        for m in pat.finditer(text):
            s = m.group(0).strip()
            if s and not any(s in o for o in out):
                out.append(s)
    return out


def rule_based_context(text: str, lang: str = "en") -> ClaimContext:
    dates = extract_dates(text)
    ents = [e for e in CAP_SPAN.findall(text) if e not in STOP_CAPS and len(e) > 2]
    loc = None
    m = LOC_PREP.search(text)
    if m:
        loc = m.group(1).strip(" ,")
    else:
        mh = HI_LOC.search(text)
        if mh:
            loc = mh.group(1)
    # claim = first sentence that contains a verb-ish length; keep it simple and transparent
    sents = re.split(r"(?<=[.!?।])\s+", text.strip())
    claim = max(sents, key=len) if sents else text
    return ClaimContext(
        claim=claim,
        claimed_date=dates[0] if dates else None,
        claimed_location=loc,
        claimed_event=None,
        entities=list(dict.fromkeys(ents))[:10],
        language=lang,
        extractor="rules",
    )


def extract_context(text: str, post_date: str | None = None, use_llm: bool = True, model: str | None = None) -> ClaimContext:
    lang = detect_language(text)["lang"]
    clean = normalize_text(text, lang=lang)
    if use_llm:
        try:
            prompt = EXTRACT_PROMPT.format(
                text=clean, post_date_line=f"Post date: {post_date}" if post_date else ""
            )
            obj = llm.generate_json(prompt, model=model)
            if obj.get("claim"):
                ents = obj.get("entities") or []
                if not isinstance(ents, list):
                    ents = [str(ents)]
                return ClaimContext(
                    claim=str(obj["claim"]),
                    claimed_date=_none(obj.get("claimed_date")),
                    claimed_location=_none(obj.get("claimed_location")),
                    claimed_event=_none(obj.get("claimed_event")),
                    entities=[str(e) for e in ents][:15],
                    language=lang,
                    extractor="llm",
                )
        except llm.OllamaUnavailable:
            pass
    ctx = rule_based_context(clean, lang)
    if ctx.claimed_date is None and post_date and re.search(r"\b(today|aaj|आज)\b", clean, re.I):
        ctx.claimed_date = post_date
    return ctx


def _none(v):
    if v is None:
        return None
    s = str(v).strip()
    return None if s.lower() in {"", "null", "none", "n/a", "unknown"} else s
