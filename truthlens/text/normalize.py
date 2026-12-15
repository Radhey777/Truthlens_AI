"""Text normalisation for English, Hindi and Hindi-English code-mixed posts."""
from __future__ import annotations

import re
import unicodedata

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
MENTION_RE = re.compile(r"(?<!\w)@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
WS_RE = re.compile(r"\s+")
REPEAT_RE = re.compile(r"(.)\1{3,}")  # "soooooo" -> "soo"
ZW_RE = re.compile(r"[​‌‍﻿]")  # zero-width chars (keep ZWJ out of Hindi conjunct? see note)


def _strip_emoji(text: str) -> str:
    try:
        import emoji

        return emoji.replace_emoji(text, replace=" ")
    except ImportError:
        return "".join(ch for ch in text if unicodedata.category(ch) not in ("So", "Cs"))


def normalize_text(
    text: str,
    lang: str | None = None,
    remove_urls: bool = True,
    keep_hashtag_words: bool = True,
    transliterate_hinglish: bool = False,
) -> str:
    """Normalise without destroying meaning.

    - Unicode NFC (important for Devanagari: composed nukta forms), mojibake fix via ftfy.
    - URLs, @mentions removed; hashtags turned into words; emoji removed.
    - Character floods shortened; whitespace collapsed. Case is preserved (entities matter).
    - Zero-width characters removed (ZWJ/ZWNJ only affect rendering of Devanagari conjuncts).
    - Optional: romanised Hinglish -> Devanagari via `indic_transliteration` (ITRANS-like,
      lossy for informal spellings, so it is off by default and only used as an extra view).
    """
    if not text:
        return ""
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = unicodedata.normalize("NFC", text)
    text = ZW_RE.sub("", text)
    if remove_urls:
        text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(lambda m: " " + m.group(1) + " " if keep_hashtag_words else " ", text)
    text = _strip_emoji(text)
    text = REPEAT_RE.sub(r"\1\1", text)
    text = WS_RE.sub(" ", text).strip()
    if transliterate_hinglish and lang == "hinglish":
        text = romanised_to_devanagari(text)
    return text


def romanised_to_devanagari(text: str) -> str:
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate

        return transliterate(text.lower(), sanscript.ITRANS, sanscript.DEVANAGARI)
    except ImportError:
        return text
