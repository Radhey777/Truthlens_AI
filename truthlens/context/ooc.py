"""Out-of-context (OOC) / temporal context module — the core contribution.

Pipeline:  image (or video keyframe) + claimed context
   -> VLM caption + entities (Ollama)                     [caption_image]
   -> evidence retrieval with caption/claim as query      [caller supplies a retrieve() fn]
   -> leakage filter (drop fact-check articles about this very claim, evidence after the FC date)
   -> LLM extracts ORIGINAL date / location / event from the evidence only, with citations
   -> compare with claimed context -> mismatch scores + earliest evidence date

Baseline (no retrieval): the VLM is asked for the original date/location from pixels alone.
"""
from __future__ import annotations

from typing import Callable

from .. import llm
from ..schemas import ClaimContext, EvidenceItem
from ..utils import LOG
from .compare import date_mismatch, event_mismatch, evidence_predates_claim, location_mismatch, parse_date, to_date

CAPTION_PROMPT = """Describe this image for a fact-checker. Return ONLY JSON:
{"caption": one factual sentence describing what is visible,
 "entities": list of recognisable people, organisations, landmarks, signs or logos,
 "visible_text": any readable text in the image (original language), or "",
 "setting": indoor/outdoor, weather, landscape, notable objects}"""

ORIGINAL_CONTEXT_PROMPT = """You are helping a fact-checker find the ORIGINAL context of an image.
Image description: {caption}
Claim being checked: {claim}

Evidence (web pages where this image or event appears). Each item has an index, source, publication date and text:
{evidence}

Using ONLY the evidence above (not your own knowledge), answer in JSON:
{{"original_date": when the image was originally taken or first published (most specific date supported by evidence, e.g. "2020-05-14" or "2020"), or null,
 "original_location": where the image was taken, or null,
 "original_event": short description of what the image actually shows, or null,
 "cited": list of evidence indices that support your answers,
 "confidence": number between 0 and 1}}
If the evidence does not say, use null. Do not guess."""

NO_RAG_PROMPT = """Look at this image. Without any other information, estimate its original context.
Claim attached to it: {claim}
Return ONLY JSON: {{"original_date": year or date or null, "original_location": place or null,
"original_event": short description or null, "confidence": number 0-1}}"""


def caption_image(image, model: str | None = None) -> dict:
    try:
        obj = llm.generate_json(CAPTION_PROMPT, images=[image], model=model or llm.DEFAULT_VLM)
        if obj.get("caption"):
            obj.setdefault("entities", [])
            return obj
    except llm.OllamaUnavailable as e:
        LOG.warning("VLM unavailable for captioning: %s", e)
    return {"caption": "", "entities": [], "visible_text": "", "setting": ""}


def build_query(ctx: ClaimContext | None, cap: dict) -> str:
    parts = [cap.get("caption", "")]
    ents = cap.get("entities") or []
    if isinstance(ents, list):
        parts.append(" ".join(map(str, ents[:6])))
    if cap.get("visible_text"):
        parts.append(str(cap["visible_text"])[:120])
    if ctx:
        parts.append(ctx.claim)
    return " ".join(p for p in parts if p).strip()


def filter_leakage(evidence: list[EvidenceItem], factcheck_date: str | None = None, drop_factcheck_sites: bool = True,
                   exclude_urls: set[str] | None = None) -> list[EvidenceItem]:
    from ..data.xfact import is_factcheck_url

    fc = to_date(parse_date(factcheck_date)) if factcheck_date else None
    out = []
    for e in evidence:
        if exclude_urls and e.url in exclude_urls:
            continue
        if drop_factcheck_sites and is_factcheck_url(e.url):
            continue
        if fc and e.date:
            d = to_date(parse_date(e.date))
            if d and d > fc:
                continue
        out.append(e)
    return out


def format_evidence(evidence: list[EvidenceItem], max_chars: int = 600, max_items: int = 10) -> str:
    lines = []
    for i, e in enumerate(evidence[:max_items]):
        lines.append(f"[{i}] source={e.source or e.url[:60]} date={e.date or 'unknown'}\n{e.text[:max_chars]}")
    return "\n\n".join(lines) if lines else "(no evidence found)"


class OOCModule:
    def __init__(self, retrieve: Callable[[str, ClaimContext | None], list[EvidenceItem]] | None = None,
                 llm_model: str | None = None, vlm_model: str | None = None, embedder=None, max_evidence: int = 10):
        self.retrieve = retrieve
        self.llm_model, self.vlm_model = llm_model, vlm_model
        self.embedder = embedder
        self.max_evidence = max_evidence

    def recover_original_context(self, caption: str, claim: str, evidence: list[EvidenceItem]) -> dict:
        if not evidence:
            return {"original_date": None, "original_location": None, "original_event": None, "cited": [], "confidence": 0.0, "method": "none"}
        try:
            obj = llm.generate_json(
                ORIGINAL_CONTEXT_PROMPT.format(caption=caption or "(no caption)", claim=claim or "(none)",
                                               evidence=format_evidence(evidence, max_items=self.max_evidence)),
                model=self.llm_model,
            )
            obj["method"] = "llm"
            obj["cited"] = [int(c) for c in (obj.get("cited") or []) if str(c).isdigit() and int(c) < len(evidence)]
            return obj
        except llm.OllamaUnavailable:
            # Non-LLM fallback: earliest date among evidence publication dates and dates written in the
            # evidence text that are not later than that item's publication date; no location/event.
            from ..text.claim_extraction import extract_dates

            cands = []
            for i, e in enumerate(evidence):
                pub = to_date(parse_date(e.date))
                if pub:
                    cands.append((pub, i))
                for ds in extract_dates(e.text[:2000]):
                    d = to_date(parse_date(ds))
                    if d and (pub is None or d <= pub) and d.year >= 1900:
                        cands.append((d, i))
            if cands:
                d, i = min(cands)
                return {"original_date": d.isoformat(), "original_location": None, "original_event": None,
                        "cited": [i], "confidence": 0.3, "method": "earliest_date_rule"}
            return {"original_date": None, "original_location": None, "original_event": None, "cited": [], "confidence": 0.0, "method": "none"}

    def no_rag_baseline(self, image, claim: str) -> dict:
        try:
            obj = llm.generate_json(NO_RAG_PROMPT.format(claim=claim or "(none)"), images=[image], model=self.vlm_model or llm.DEFAULT_VLM)
            obj["method"] = "vlm_no_rag"
            return obj
        except llm.OllamaUnavailable:
            return {"original_date": None, "original_location": None, "original_event": None, "confidence": 0.0, "method": "none"}

    def run(self, image, ctx: ClaimContext, evidence: list[EvidenceItem] | None = None, caption: dict | None = None,
            factcheck_date: str | None = None, drop_factcheck_sites: bool = False) -> dict:
        """At inference fact-check articles are the BEST evidence, so they are kept by default. The leakage
        filter (drop_factcheck_sites=True + factcheck_date) is for benchmark evaluation only."""
        cap = caption or (caption_image(image, self.vlm_model) if image is not None else {"caption": "", "entities": []})
        if evidence is None:
            evidence = self.retrieve(build_query(ctx, cap), ctx) if self.retrieve else []
        evidence = filter_leakage(evidence, factcheck_date, drop_factcheck_sites=drop_factcheck_sites)[: self.max_evidence]
        orig = self.recover_original_context(cap.get("caption", ""), ctx.claim if ctx else "", evidence)
        dm = date_mismatch(ctx.claimed_date, orig.get("original_date")) if ctx else None
        pre, earliest = evidence_predates_claim(ctx.claimed_date if ctx else None, [e.date for e in evidence])
        if pre is not None:
            dm = max(dm or 0.0, pre) if dm is not None else pre
        lm = location_mismatch(ctx.claimed_location, orig.get("original_location")) if ctx else None
        em = event_mismatch(ctx.claimed_event, orig.get("original_event"), self.embedder) if ctx else None
        return {
            "caption": cap,
            "original_context": orig,
            "date_mismatch": dm,
            "location_mismatch": lm,
            "event_mismatch": em,
            "earliest_evidence_date": earliest,
            "evidence": evidence,
        }
