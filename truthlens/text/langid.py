"""Language identification for EN / HI / Hinglish (romanised Hindi or mixed script) / other.

Strategy (transparent, no trained detector needed):
1. Script ratios: Devanagari share of letters. Mostly Devanagari -> "hi"; Bengali script -> "bn".
2. Mixed Devanagari + Latin -> "hinglish" (code-mixed, mixed script).
3. Latin script: count hits from a romanised-Hindi function-word lexicon. If the share of
   such tokens is >= threshold -> "hinglish" (romanised code-mixed).
4. Otherwise fall back to `langid` (pure-Python, trained on general text, not a task model).
"""
from __future__ import annotations

import re
import unicodedata

# High-precision romanised Hindi function words / very frequent tokens. Kept short on
# purpose: ambiguous tokens that are also English words ("to", "me", "is") are excluded.
HINGLISH_LEXICON = {
    "hai", "hain", "tha", "thi", "ho", "hoga", "hogi", "kya", "kyu", "kyun", "kyon",
    "nahi", "nahin", "nhi", "mat", "aur", "ya", "lekin", "par", "pe", "ka", "ki", "ke", "ko",
    "se", "mein", "mai", "hum", "tum", "aap", "yeh", "ye", "woh", "wo", "vo",
    "ek", "teen", "sab", "sabhi", "kuch", "bahut", "bohot", "bhi", "sirf", "abhi", "kab",
    "kaise", "kaisa", "kahan", "jab", "tab", "agar", "toh", "phir", "fir", "wala", "wali",
    "wale", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "kar", "karo", "karna", "kiya",
    "diya", "liya", "dekho", "dekhiye", "sach", "jhooth", "jhoot", "khabar", "logon", "log",
    "saal", "pehle", "baad", "yahan", "wahan", "apne", "apna", "unka", "unki", "iska", "uska",
    "inhone", "unhone", "bhai", "ji", "bilkul", "accha", "acha", "yaar", "matlab", "sahi", "galat", "zaroor", "jarur", "desh",
}

_TOKEN = re.compile(r"[A-Za-z]+")  # lexicon is romanised, so Latin tokens are enough


def _script_counts(text: str) -> dict[str, int]:
    counts = {"deva": 0, "beng": 0, "latin": 0, "other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:
            counts["deva"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["beng"] += 1
        elif ch.isascii() or "LATIN" in unicodedata.name(ch, ""):
            counts["latin"] += 1
        else:
            counts["other"] += 1
    return counts


def detect_language(text: str, hinglish_threshold: float = 0.2) -> dict:
    """Return {"lang": en|hi|bn|hinglish|<iso>|unk, "confidence": float, "script": ...}."""
    text = text or ""
    c = _script_counts(text)
    total = sum(c.values())
    if total == 0:
        return {"lang": "unk", "confidence": 0.0, "script": "none"}
    deva, beng, latin = c["deva"] / total, c["beng"] / total, c["latin"] / total

    if beng > 0.5:
        return {"lang": "bn", "confidence": round(beng, 3), "script": "bengali"}
    if deva > 0.85:
        return {"lang": "hi", "confidence": round(deva, 3), "script": "devanagari"}
    if deva > 0.05 and latin > 0.15:  # any real Devanagari mixed with Latin words
        return {"lang": "hinglish", "confidence": round(min(deva, latin) * 2, 3), "script": "mixed"}

    if latin > 0.5:
        toks = [t.lower() for t in _TOKEN.findall(text)]
        if toks:
            share = sum(t in HINGLISH_LEXICON for t in toks) / len(toks)
            if share >= hinglish_threshold:
                return {"lang": "hinglish", "confidence": round(min(1.0, share * 2), 3), "script": "latin"}
        try:
            import langid

            lang, _ = langid.classify(text)
            return {"lang": lang, "confidence": 0.8, "script": "latin"}
        except ImportError:
            return {"lang": "en", "confidence": 0.5, "script": "latin"}

    try:
        import langid

        lang, _ = langid.classify(text)
        return {"lang": lang, "confidence": 0.6, "script": "other"}
    except ImportError:
        return {"lang": "unk", "confidence": 0.0, "script": "other"}
