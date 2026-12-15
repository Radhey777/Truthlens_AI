"""Evidence reader for live web results: multilingual natural-language inference (NLI).

The X-FACT claim verifier was trained on fact-checking metadata/snippets and is unreliable on raw web
search snippets, so for open-web evidence TruthLens asks a general multilingual NLI model whether each
snippet entails or contradicts the claim and averages over the most relevant snippets.
Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (MIT) — a general NLI model, not a
fake-news detector. Demo component; it is not part of the reported X-FACT results.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np

from ..utils import LOG, get_device, keep_in_ram

DEFAULT_NLI = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


class EvidenceNLI:
    def __init__(self, model_name: str = DEFAULT_NLI, max_length: int = 256):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = keep_in_ram(AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval())
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent = next(k for n, k in lab.items() if n.startswith("entail"))
        self.i_con = next(k for n, k in lab.items() if n.startswith("contra"))
        self.max_length = max_length
        LOG.info("evidence NLI loaded: %s", model_name)

    def score(self, claim: str, passages: list[str], weights: list[float] | None = None, gate: bool = True) -> dict:
        """Mean P(entailment) / P(contradiction) of the claim given each passage.

        gate=True (web evidence): misspelt names are first corrected from the evidence ("Viral kohli" ->
        "Virat Kohli"), and a passage may only SUPPORT the claim if it talks about (almost) all the people /
        places / things the claim names in one sentence: a page about Aishwarya Rai's marriage says nothing
        about who Virat Kohli married, although an NLI model tends to call it "entailment".
        """
        import torch

        if not passages:
            return {"SUPPORTS": 0.0, "REFUTES": 0.0, "NOT_ENOUGH_INFO": 1.0}
        self.last_relation = None
        if gate:
            claim = correct_names(claim, passages)
            from .relations import spouse_check

            rel = spouse_check(claim, passages)  # "X's wife is Y": read the names the evidence gives directly
            if rel:
                self.last_relation = rel
                LOG.info("spouse rule: %s", rel)
                hi, lo = 0.92, 0.04
                return ({"SUPPORTS": hi, "REFUTES": lo, "NOT_ENOUGH_INFO": lo} if rel["verdict"] == "SUPPORTS"
                        else {"SUPPORTS": lo, "REFUTES": hi, "NOT_ENOUGH_INFO": lo})
        enc = self.tok(passages, [claim] * len(passages), truncation=True, max_length=self.max_length,
                       padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            p = torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
        e, c = p[:, self.i_ent], p[:, self.i_con]
        w = np.ones(len(e)) if weights is None else np.asarray(weights, dtype=float).copy()
        if gate:
            ents = claim_entities(claim, passages)
            if ents:
                cov = np.array([entity_coverage(ents, t) for t in passages])
                e = np.where(cov >= 0.75, e, 0.0)       # support needs (almost) the whole claim in one sentence
                c = np.where(cov > 0.0, c, 0.0)         # a refutation must at least be about the same subject
                w = np.where(np.array([_cross_script(t) for t in passages]), w * 0.5, w)  # NLI is weaker across scripts
        # average only over passages that take a side (entail or contradict >= 0.5); passages that merely mention
        # the topic are neutral and would otherwise drag every verdict towards "not enough evidence".
        # Each passage is weighted by the reliability of its source (fact-check articles get the largest weight).
        dec = np.maximum(e, c) >= 0.5
        if dec.sum() >= 2:
            e, c, w = e[dec], c[dec], w[dec]
        ent, con = float(np.average(e, weights=w)), float(np.average(c, weights=w))
        return {"SUPPORTS": ent, "REFUTES": con, "NOT_ENOUGH_INFO": max(0.0, 1.0 - ent - con)}


def passage_weight(url: str) -> float:
    """Source reliability, x3 for professional fact-check articles (they evaluate the claim directly)."""
    from ..retrieval.source_reliability import reliability

    r = reliability(url)
    return r * 3 if r >= 0.95 else r


# ---------------------------------------------------------------- entity checks for web evidence
_STOP = set("""a an the is are was were be been being am of in on at to for from by with and or not no but as it its
this that these those he she they his her their him them who whom which what when where why how has have had do does
did will would can could should may might shall also than then there here into over after before about very just
name named wife husband son daughter""".split())
_DATES = set("""january february march april may june july august september october november december jan feb mar apr
jun jul aug sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday""".split())
_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_SEG = re.compile(r"(?<=[.!?|·])\s+|\.\.\.|…|\s[-–—|]\s")


def _latin(w: str) -> bool:
    return bool(re.match(r"[A-Za-z0-9]", w))


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _same(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    return a == b or (len(a) >= 4 and len(b) >= 4 and a[0] == b[0] and _sim(a, b) >= 0.8)


def correct_names(claim: str, passages: list[str]) -> str:
    """Fix misspelt names in the claim using the spelling that the evidence uses many times.

    A word is replaced only when (a) the evidence never uses it next to its neighbour but often uses a
    near-identical word there ("Viral kohli" -> "Virat Kohli"), or (b) the evidence never uses the word at
    all but often uses a near-identical one ("ashwariya" -> "Aishwarya")."""
    toks = _WORD.findall(claim)
    if not toks or not any(_latin(t) for t in toks):
        return claim
    words = [w for p in passages for w in _WORD.findall(p)]
    low = [w.lower() for w in words]
    uni = Counter(low)
    bi = Counter(zip(low, low[1:]))
    spelled = {}
    for w in words:  # most frequent capitalisation of each word
        spelled.setdefault(w.lower(), Counter())[w] += 1
    fixed = {}
    for i, t in enumerate(toks):
        tl = t.lower()
        if len(tl) < 4 or not _latin(tl) or tl in _STOP or tl.isdigit():
            continue
        cands = [(w, n) for w, n in uni.items() if w != tl and n >= 2 and _same(tl, w)]
        if not cands:
            continue
        best = None
        if uni.get(tl, 0) == 0:
            best = max(cands, key=lambda x: (_sim(tl, x[0]), x[1]))[0]
        else:  # the word exists in the evidence (e.g. "viral"), so only fix it where a neighbour shows the right name
            for j in (i - 1, i + 1):
                if 0 <= j < len(toks):
                    nb = toks[j].lower()
                    pair = (tl, nb) if j > i else (nb, tl)
                    if bi.get(pair, 0):
                        continue
                    for w, _ in cands:
                        if bi.get((w, nb) if j > i else (nb, w), 0) >= 2:
                            best = w
                            break
                if best:
                    break
        if best:
            fixed[t] = spelled[best].most_common(1)[0][0]
    if not fixed:
        return claim
    out = _WORD.sub(lambda m: fixed.get(m.group(0), m.group(0)), claim)
    LOG.info("claim spelling corrected from evidence: %r -> %r", claim, out)
    return out


def claim_entities(claim: str, passages: list[str]) -> list[str]:
    """Names / numbers in the claim: words capitalised in the claim (not as first word) or written with a
    capital letter in the middle of a sentence in the evidence (users often type names in lower case)."""
    toks = [t for t in _WORD.findall(claim) if _latin(t)]
    if not toks:
        return []
    caps, lower = Counter(), Counter()
    for p in passages:
        for m in re.finditer(r"(?<![.!?|·]\s)(?<!^)\b([A-Z][\w'-]+)", p):
            caps[m.group(1).lower()] += 1
        for m in re.finditer(r"\b([a-z][\w'-]+)", p):
            lower[m.group(1)] += 1
    ents = []
    for i, t in enumerate(toks):
        tl = t.lower()
        if tl in _STOP or len(tl) < 2 or tl in _DATES or re.fullmatch(r"(1[89]|20)\d\d", tl):
            continue  # dates are left to the NLI model (snippets often put them in a separate "Aug 23, 2023 ·" part)
        # a name is written with a capital letter in the evidence more often than not ("Moon", "Kohli"),
        # unlike ordinary words that are only capitalised in headlines ("Landed Near")
        named = caps.get(tl, 0) >= 2 and caps.get(tl, 0) > lower.get(tl, 0)
        if any(ch.isdigit() for ch in tl) or (i > 0 and t[0].isupper() and lower.get(tl, 0) <= caps.get(tl, 0)) or named:
            if tl not in ents:
                ents.append(tl)
    return ents


def _has(e: str, words: set[str]) -> bool:
    """Exact word match (the claim was already spell-corrected), allowing "Kohli's" / plural forms."""
    return e in words or any(w.startswith(e) and len(w) - len(e) <= 2 and w[len(e)] in "'s" for w in words if len(w) > len(e))


def _cross_script(passage: str) -> bool:
    pw = _WORD.findall(passage)
    return bool(pw) and sum(_latin(w) for w in pw) < 0.5 * len(pw)


def entity_coverage(ents: list[str], passage: str) -> float:
    """Best share of the claim's entities that appear together in one sentence/snippet of the passage.
    A passage mostly in another script cannot be checked word by word: it counts as being about the
    subject (it may refute) but not as confirming every name (it cannot support on its own)."""
    if not ents:
        return 1.0
    pw = _WORD.findall(passage)
    if pw and sum(_latin(w) for w in pw) < 0.5 * len(pw):
        return 0.5
    best = 0.0
    for seg in _SEG.split(passage):
        sw = {w.lower() for w in _WORD.findall(seg or "")}
        if sw:
            best = max(best, sum(_has(e, sw) for e in ents) / len(ents))
    return best
