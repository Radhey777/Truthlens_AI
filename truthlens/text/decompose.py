"""Split a compound claim into simple parts so each part can be verified on its own.

"Modi ji is married and his wife is Aishwarya Rai" -> ["Modi ji is married", "Modi ji's wife is Aishwarya Rai"].
Rule-based (no LLM): split on conjunctions in EN/HI/MR/BN/TA, keep parts with >= 3 words, and replace a leading
pronoun in later parts with the subject of the first part so each part can be searched on its own.
"""
from __future__ import annotations

import re

_CONJ = r"(?:and|but|also|while|whereas|और|लेकिन|किंतु|परंतु|तथा|एवं|आणि|पण|एবং|এবং|কিন্তু|আর|மற்றும்|ஆனால்)"
_SPLIT = re.compile(rf"\s+{_CONJ}\s+|\s*;\s*", re.IGNORECASE)

_EN_POSS = {"his", "her", "their", "its"}
_EN_NOM = {"he", "she", "they", "it"}
_EN_REL = {"wife", "husband", "spouse", "son", "daughter", "father", "mother", "brother", "sister", "family", "name", "age",
           "birthday", "house", "home", "party", "salary", "car", "education", "degree", "caste", "religion", "girlfriend",
           "boyfriend", "kids", "children", "child", "parents", "real"}
_EN_VERB = {"is", "was", "are", "were", "has", "have", "had", "will", "did", "does", "do", "can", "got", "became"}
# possessive pronoun -> postposition that follows the subject
_HI_POSS = {"उनकी": "की", "उनका": "का", "उनके": "के", "उसकी": "की", "उसका": "का", "उसके": "के", "इनकी": "की", "इनका": "का",
            "त्यांची": "ची", "त्याची": "ची", "त्यांचा": "चा", "त्याचा": "चा", "त्यांचे": "चे", "त्याचे": "चे",
            "তাঁর": "এর", "তার": "এর", "அவரது": "இன்", "அவருடைய": "இன்"}
_HI_NOM = {"वह", "वे", "ये", "यह", "ते", "ती", "তিনি", "সে", "அவர்", "அவன்", "அவள்"}


def _subject(first: str) -> str:
    w = first.split()
    for i, tok in enumerate(w):
        if i > 0 and (tok.lower() in _EN_VERB or (tok.isalpha() and tok.islower() and tok.endswith(("ed", "es")))):
            return " ".join(w[:i])
    return " ".join(w[:2])


def _resolve(part: str, subj: str) -> str:
    w = part.split()
    if not w or not subj:
        return part
    head = w[0].lower()
    low = [x.lower() for x in w]
    if head == "is" and "is" in low[1:]:  # common typo: "is wife is X" for "his wife is X"
        return " ".join([subj + "'s"] + w[1:])
    if head in _EN_VERB:  # subject left out: "Modi is married and is a vegetarian"
        return " ".join([subj] + w)
    if head in _EN_REL:  # "Modi is married and wife is X" -> "Modi's wife is X"
        return " ".join([subj + "'s"] + w)
    if head in _EN_POSS:
        return " ".join([subj + "'s"] + w[1:])
    if head in _EN_NOM:
        return " ".join([subj] + w[1:])
    if w[0] in _HI_POSS:
        return " ".join([subj, _HI_POSS[w[0]]] + w[1:])
    if w[0] in _HI_NOM:
        return " ".join([subj] + w[1:])
    return part


def split_claim(text: str, max_parts: int = 4) -> list[str]:
    text = (text or "").strip().rstrip("।.!?")
    raw = [p.strip(" ,") for p in _SPLIT.split(text) if p and p.strip(" ,")]
    parts: list[str] = []
    for p in raw:
        if parts and len(p.split()) < 3:  # too short to be a claim on its own ("India and Pakistan")
            parts[-1] = f"{parts[-1]} {p}"
        else:
            parts.append(p)
    if len(parts) < 2 or any(len(p.split()) < 3 for p in parts):
        return [text]
    subj = _subject(parts[0])
    return [parts[0]] + [_resolve(p, subj) for p in parts[1:max_parts]]
