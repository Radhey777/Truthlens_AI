"""Read the headline from a screenshot of a news post / article (EasyOCR, Apache-2.0).

Used only when the user uploads an image without typing any text: the largest, confidently read text lines
(the headline) become the claim that is fact-checked. Scripts: Latin + Devanagari (English, Hindi, Marathi).
"""
from __future__ import annotations

from ..utils import LOG

_READER = None


def reader():
    global _READER
    if _READER is None:
        import easyocr  # optional dependency

        _READER = easyocr.Reader(["hi", "en"], gpu=False, verbose=False)
    return _READER


_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _clean(txt: str) -> str:
    """Normalise digits and drop number fragments that OCR typically garbles (keep years and small numbers)."""
    out = []
    for w in txt.translate(_DEVA_DIGITS).split():
        if any(ch.isalpha() for ch in w):
            out.append(w)
        else:
            digits = "".join(ch for ch in w if ch.isdigit())
            if (len(digits) == 4 and digits[:2] in ("19", "20")) or 0 < len(digits) <= 2:
                out.append(digits)
    return " ".join(out).strip()


def read_headline(image, max_side: int = 1400) -> str:
    """Return the headline-like text in the image ('' if none / OCR unavailable)."""
    try:
        import numpy as np
        from PIL import Image

        im = image if hasattr(image, "convert") else Image.open(image)
        im = im.convert("RGB")
        s = min(1.0, max_side / max(im.size))
        if s < 1:
            im = im.resize((int(im.width * s), int(im.height * s)))
        arr = np.asarray(im)
        r = reader()
        # detect all text boxes, but only *read* the tallest ones (the headline): reading every small
        # menu/caption box is what makes OCR slow on a CPU
        hor, _free = r.detect(arr, canvas_size=max_side)
        hor = sorted(hor[0], key=lambda b: -(b[3] - b[2]))[:12]  # boxes are [x_min, x_max, y_min, y_max]
        rows = r.recognize(arr, horizontal_list=hor, free_list=[]) if hor else []
    except Exception as e:  # easyocr missing, model download failed, unreadable image
        LOG.warning("OCR unavailable: %s", e)
        return ""
    lines = []
    for box, txt, conf in rows:
        txt = _clean(txt)
        words = [w for w in txt.split() if sum(ch.isalpha() for ch in w) >= 2]
        if conf < 0.2 or not words:  # big headline fonts are often read with low confidence
            continue
        h = box[2][1] - box[0][1]
        lines.append((h, box[0][1], box[0][0], txt))
    if not lines:
        return ""
    # the headline = the tallest text line plus the lines of similar size directly above/below it
    lines.sort(key=lambda l: -l[0])
    hmax = lines[0][0]
    cand = sorted([l for l in lines if l[0] >= 0.75 * hmax], key=lambda l: l[1])
    block = [lines[0]]
    grew = True
    while grew:
        grew = False
        for l in cand:
            if l not in block and any(abs(l[1] - b[1]) <= 1.6 * hmax for b in block):
                block.append(l)
                grew = True
    if sum(len(l[3].split()) for l in block) < 3:  # one big word (logo, watermark) is not a headline
        return ""
    block.sort(key=lambda l: (l[1], l[2]))  # reading order
    return " ".join(l[3] for l in block)[:300]
