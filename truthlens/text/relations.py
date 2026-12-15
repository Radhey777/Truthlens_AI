"""Rule-based check for "who is X's wife / husband" claims on live web evidence.

General NLI models are weak on this kind of claim: a page saying "Katrina Kaif never married Salman Khan"
or "Aishwarya Rai got married to a businessman" mentions the right names and is often scored as
"entailment" for "Salman Khan's wife is Katrina Kaif". For spouse claims TruthLens therefore reads the
evidence directly: it collects the names the evidence gives as X's spouse ("X's wife N", "N, the wife of X",
"X is married to N", "N ... with her husband X", Hindi "X की पत्नी N") and compares them with the claimed name.
This is a transparent rule, not a learned model. It returns None whenever the evidence is not clear.
"""
from __future__ import annotations

import re
from collections import Counter

HON = {"ji", "sir", "shri", "sri", "mr", "mrs", "ms", "dr", "pm", "prime", "minister", "president", "cm", "जी", "श्री"}
EN_CLAIM = [
    re.compile(r"^(?P<x>.+?)(?:'s|’s| ki| ka| ke)?\s+(?:wife|husband|spouse|patni|pati)(?:'s)?(?:\s+(?:name|ka naam|ki naam|naam))?"
               r"\s+(?:is|was|hai|he|h|hain)\s+(?:named\s+|called\s+)?(?P<y>.+?)[.!?]*$", re.I),
    re.compile(r"^(?P<x>.+?)\s+(?:is|was|got|has been)\s+married\s+(?:to|with)\s+(?P<y>.+?)[.!?]*$", re.I),
    re.compile(r"^(?P<y>.+?)\s+(?:is|was)\s+(?:the\s+)?(?:wife|husband|spouse)\s+of\s+(?P<x>.+?)[.!?]*$", re.I),
    re.compile(r"^(?P<y>.+?)\s+(?:is|was)\s+(?P<x>.+?)(?:'s|’s)\s+(?:wife|husband|spouse)[.!?]*$", re.I),
]
HI_CLAIM = re.compile(r"^(?P<x>.+?)\s+(?:की|के)\s+(?:पत्नी|पति|धर्मपत्नी)\s+(?:का\s+नाम\s+)?(?P<y>.+?)\s*(?:है|हैं|थी|था|थीं)?\s*[।.!?]*$")
NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"
HI_NAME = r"[ऀ-ॿ]{2,}"
NOT_NAME = set("""she he his her the they this that it who indian bollywood actress actor star cricketer
politician prime minister chief former estranged late wife husband and with also fact check know read age family jan feb mar apr may jun jul aug sep oct nov dec
wiki biography height news""".split())
NEVER = re.compile(r"\b(?:never (?:got )?married|unmarried|not married|is single|remained single|bachelor|अविवाहित|कुंवारे)\b", re.I)


def parse_spouse_claim(claim: str):
    c = re.sub(r"\s+", " ", (claim or "").strip())
    for p in EN_CLAIM + [HI_CLAIM]:
        m = p.match(c)
        if m:
            x = [t for t in re.findall(r"[\w\u0900-\u097F]+", m.group("x")) if t.lower() not in HON]
            y = [t for t in re.findall(r"[\w\u0900-\u097F]+", m.group("y")) if t.lower() not in HON]
            if x and y and len(x) <= 4 and len(y) <= 4:
                return x, y
    return None


def _norm(t: str) -> str:
    return t.lower().strip("'’")


def spouse_check(claim: str, passages: list[str]) -> dict | None:
    """{'verdict': 'SUPPORTS'|'REFUTES', 'claimed': ..., 'found': {...}} or None when unclear."""
    parsed = parse_spouse_claim(claim)
    if not parsed:
        return None
    x, y = parsed
    # last two names of the person ("Virat Kohli", "Rukh Khan") or the only one ("Modi"); case-insensitive
    k = r"(?i:" + r"\s+".join(re.escape(t) for t in x[-2:]) + ")"
    K = rf"(?:{NAME}\s+)?{k}"  # allow the full name in front of it
    pre = r"(?:the\s+)?(?:[A-Za-z-]+\s+){0,3}?"  # "the actress", "Indian cricketer"
    pats = [
        rf"\b{K}(?:'s|’s)?\s+(?:wife|husband|spouse)[,:]?\s+{pre}(?P<n>{NAME})",
        rf"\b{K}\b[^.|]{{0,60}}?\b(?:is|was|got|been)\s+married\s+(?:to|with)\s+{pre}(?P<n>{NAME})",
        rf"\b{K}\b[^.|]{{0,60}}?\b(?:his|her)\s+(?:wife|spouse|husband)\s+(?:was|is|,)?\s*{pre}(?P<n>{NAME})",
        rf"\b{K}\b[^.|]{{0,60}}?\bname of his wife is\s+(?P<n>{NAME})",
        rf"(?P<n>{NAME})\s*,?\s+(?:is\s+|was\s+)?(?:the\s+)?(?:estranged\s+|former\s+)?(?:wife|husband|spouse)\s+of\s+{pre}{K}",
        rf"(?P<n>{NAME})[^.|]{{0,40}}?\b(?:is|was|got)\s+married\s+(?:to|with)\s+{pre}{K}",
        rf"(?P<n>{NAME})\s+with\s+(?:her|his)\s+(?:husband|wife)\s+{pre}{K}",
        rf"(?P<n>{NAME})\b[^.|·]{{0,100}}?\b(?:wife|husband|spouse)\s+of\s+{pre}{K}",
        rf"(?P<n>{NAME})\b[^.|·]{{0,60}}?\b(?:her|his)\s+(?:husband|wife)\s+{pre}{K}",
        rf"{k}\s+(?:की|के)\s+(?:पत्नी|पति)\s+(?:का\s+नाम\s+)?(?P<n>{HI_NAME})",
        rf"{k}\s+और\s+(?P<n>{HI_NAME})\s+की\s+शादी",
    ]
    xs = {_norm(t) for t in x}
    found = Counter()
    never = 0
    for p in passages:
        for pat in pats:
            for m in re.finditer(pat, p):
                n = m.group("n")
                if n.lower() in ("she", "he"):  # "She is the wife of X" -> the person the page is about (its title)
                    t0 = re.match(rf"\s*(?P<n>{NAME})", p)
                    n = t0.group("n") if t0 else n
                toks = [_norm(t) for t in n.split()]
                toks = [t for t in toks if t not in xs and t not in HON and t not in NOT_NAME]
                if toks:
                    found[" ".join(toks)] += 1
        for sent in re.split(r"(?<=[.!?|।])\s+|\.\.\.", p):
            s = sent.lower()
            if NEVER.search(sent) and _norm(x[-1]) in s and _norm(y[0]) in s:
                never += 1
    for short in sorted(found, key=len):  # "Sharma" counts for "Anushka Sharma"
        longer = [n for n in found if n != short and set(short.split()) < set(n.split())]
        if longer:
            found[max(longer, key=lambda n: found[n])] += found.pop(short)
    first = _norm(y[0])
    ys = {_norm(t) for t in y} - xs

    def is_y(name):  # "Anushka Sharma" / "Sharma" / "Aishwarya Rai Bachchan" all match the claimed person
        return any(t in ys or (len(t) >= 5 and any(len(u) >= 5 and t[:4] == u[:4] for u in ys)) for t in name.split())

    hits = sum(n for name, n in found.items() if is_y(name))
    other = Counter({name: n for name, n in found.items() if not is_y(name)})
    top = other.most_common(1)[0][1] if other else 0
    res = {"claimed": " ".join(y), "found": dict(found.most_common(5)), "never_married": never}
    if never and not hits:
        return {**res, "verdict": "REFUTES"}
    if hits >= 2 and hits >= top:
        return {**res, "verdict": "SUPPORTS"}
    if top >= 2 and hits == 0:
        return {**res, "verdict": "REFUTES"}
    return None
