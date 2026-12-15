"""Compare a claimed context with the original context recovered from evidence.

All scores are in [0, 1] where 1 = strong mismatch, or None when not comparable.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from functools import lru_cache

MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS["sept"] = 9
HI_MONTHS = {"जनवरी": 1, "फरवरी": 2, "मार्च": 3, "अप्रैल": 4, "मई": 5, "जून": 6, "जुलाई": 7, "अगस्त": 8, "सितंबर": 9, "अक्टूबर": 10, "नवंबर": 11, "दिसंबर": 12}

YEAR = re.compile(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)")
ISO = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})(?:-(\d{1,2}))?")
DMY = re.compile(r"(?<!\d)(\d{1,2})[/.](\d{1,2})[/.](\d{4})")


def parse_date(s) -> dict | None:
    """Parse free-text dates into {year, month, day} (partial allowed). Takes the FIRST date mentioned."""
    if s is None:
        return None
    s = str(s).strip()
    if not s or s.lower() in {"none", "null", "not enough information", "unknown"}:
        return None
    m = ISO.search(s)
    if m and 1800 < int(m.group(1)) < 2100:
        return {"year": int(m.group(1)), "month": int(m.group(2)), "day": int(m.group(3)) if m.group(3) else None}
    m = DMY.search(s)
    if m:
        return {"year": int(m.group(3)), "month": int(m.group(2)), "day": int(m.group(1))}
    low = s.lower()
    y = YEAR.search(low)
    if not y:
        return None
    month = None
    for name, num in list(MONTHS.items()) + list(HI_MONTHS.items()):
        if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", low):
            month = num
            break
    d = re.search(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?[a-zऀ-ॿ]+\s+\d{4}", low)
    return {"year": int(y.group(1)), "month": month, "day": int(d.group(1)) if (d and month) else None}


def to_date(d: dict | None) -> date | None:
    if not d:
        return None
    try:
        return date(d["year"], d.get("month") or 1, d.get("day") or 1)
    except ValueError:
        return None


def date_mismatch(claimed, original) -> float | None:
    """1.0 if years differ; 0.6 if same year but months differ; 0 if consistent at the shared granularity."""
    a, b = parse_date(claimed), parse_date(original)
    if not a or not b:
        return None
    if a["year"] != b["year"]:
        # one-year boundary cases (e.g. Dec vs Jan) are softened
        return 0.8 if abs(a["year"] - b["year"]) == 1 and a.get("month") and b.get("month") and abs((a["year"] * 12 + a["month"]) - (b["year"] * 12 + b["month"])) <= 2 else 1.0
    if a.get("month") and b.get("month") and a["month"] != b["month"]:
        return 0.6
    return 0.0


def evidence_predates_claim(claimed, evidence_dates: list) -> tuple[float | None, str | None]:
    """If the media appears in evidence published BEFORE the claimed event date, the claim is temporally
    impossible. Returns (score, earliest_date_iso)."""
    c = to_date(parse_date(claimed))
    ds = sorted(d for d in (to_date(parse_date(x)) for x in evidence_dates) if d)
    if not ds:
        return None, None
    earliest = ds[0]
    if c is None:
        return None, earliest.isoformat()
    pc = parse_date(claimed)
    # compare at the claimed granularity: claimed "2025" vs evidence 2020-05 -> earlier
    if pc.get("month") is None:
        earlier = earliest.year < c.year
    else:
        earlier = (earliest.year, earliest.month) < (c.year, c.month)
    return (1.0 if earlier else 0.0), earliest.isoformat()


# -------------------------------------------------------------- location
def _norm_loc(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"\b(the|city|district|state|region|province|town|village|of|in|near|area|county)\b", " ", s)
    from ..retrieval.index import tokenize  # Indic-safe tokenizer (keeps matras / nukta)

    return [t for t in tokenize(s) if len(t) > 1]


@lru_cache(maxsize=1)
def _gazetteer() -> dict:
    """query -> {country, hierarchy} from the 5Pils GeoNames file (offline, no API calls)."""
    from ..utils import load_json, path

    p = path("raw", "5pils", "dataset", "geonames_results.json")
    out = {}
    if p.exists():
        for g in load_json(p):
            q = (g.get("query") or "").lower().strip()
            if q and q not in out:
                out[q] = {"country": g.get("countryName"), "hierarchy": g.get("hierarchy") or []}
    return out


COUNTRY_ALIASES = {"india": "India", "bharat": "India", "भारत": "India", "pakistan": "Pakistan", "bangladesh": "Bangladesh",
                   "nepal": "Nepal", "sri lanka": "Sri Lanka", "usa": "United States", "us": "United States",
                   "united states": "United States", "america": "United States", "uk": "United Kingdom",
                   "england": "United Kingdom", "china": "China", "afghanistan": "Afghanistan", "ukraine": "Ukraine",
                   "russia": "Russia", "israel": "Israel", "palestine": "Palestine", "gaza": "Palestine",
                   "kenya": "Kenya", "ethiopia": "Ethiopia", "nigeria": "Nigeria", "turkey": "Turkey", "türkiye": "Turkey",
                   "syria": "Syria", "iran": "Iran", "iraq": "Iraq", "philippines": "Philippines", "japan": "Japan",
                   "indonesia": "Indonesia", "south africa": "South Africa", "uganda": "Uganda", "tanzania": "Tanzania",
                   "somalia": "Somalia", "sudan": "Sudan", "brazil": "Brazil", "france": "France", "germany": "Germany"}


def country_of(loc: str) -> str | None:
    if not loc:
        return None
    low = loc.lower()
    g = _gazetteer()
    if low.strip() in g:
        return g[low.strip()]["country"]
    for part in [p.strip() for p in re.split(r"[,;/]", low) if p.strip()][::-1]:
        if part in COUNTRY_ALIASES:
            return COUNTRY_ALIASES[part]
        if part in g and g[part]["country"]:
            return g[part]["country"]
    for alias, c in COUNTRY_ALIASES.items():
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", low):
            return c
    return None


def location_mismatch(claimed, original) -> float | None:
    """0 if one location's tokens are contained in the other (Delhi vs New Delhi, India); 1 if countries differ;
    otherwise 1 - token containment."""
    if not claimed or not original:
        return None
    a, b = set(_norm_loc(claimed)), set(_norm_loc(original))
    if not a or not b:
        return None
    contain = len(a & b) / min(len(a), len(b))
    ca, cb = country_of(claimed), country_of(original)
    if ca and cb and ca != cb:
        return 1.0
    if contain >= 0.99:
        return 0.0
    if ca and cb and ca == cb:
        return round(0.5 * (1 - contain), 3)  # same country, different place
    return round(1 - contain, 3)


# -------------------------------------------------------------- event
def event_mismatch(claimed_event, original_event, embedder=None) -> float | None:
    """1 - cosine similarity of multilingual sentence embeddings, rescaled; token-Jaccard fallback."""
    if not claimed_event or not original_event:
        return None
    if embedder is not None:
        e = embedder.encode([claimed_event, original_event], "query")
        sim = float((e[0] * e[1]).sum())
        # E5 cosine sims concentrate in [0.7, 1.0]; rescale so 0.75 -> 1 (mismatch), 0.95 -> 0
        return float(min(1.0, max(0.0, (0.95 - sim) / 0.20)))
    a, b = set(_norm_loc(claimed_event)), set(_norm_loc(original_event))
    if not a or not b:
        return None
    return round(1 - len(a & b) / len(a | b), 3)
