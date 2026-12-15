"""5Pils loader (Tonglet, Moens & Gurevych, EMNLP 2024). Annotations CC-BY-SA-4.0, code Apache-2.0.

5Pils is split temporally by the authors (train < val < test by fact-check date), which we
keep. Almost all items are out-of-context/manipulated (only 7 'true' images), so OOC
*detection* needs negatives. We build them in a documented way:

  positive (OOC=1): image + the claim's context (claimed_date / claimed_location)
  negative (OOC=0): the same image + its TRUE context (date / location from the annotation)

This "true-vs-claimed context" pairing is standard for OOC benchmarks (cf. NewsCLIPpings,
5Pils-OOC in COVE, NAACL 2025) but is easier than the wild because the negative context is
exactly the annotated one. It is reported as such.
"""
from __future__ import annotations

from pathlib import Path

from ..utils import load_json, path


def fivepils_dir() -> Path:
    return path("raw", "5pils")


def load_split(split: str, root: str | Path | None = None) -> list[dict]:
    root = Path(root) if root else fivepils_dir()
    recs = load_json(root / "dataset" / f"{split}.json")
    for i, r in enumerate(recs):
        r["uid"] = f"5pils-{split}-{i}"
        r["split"] = split
        r["abs_image_path"] = str(root / r["image_path"])
    return recs


def year_of(s) -> int | None:
    import re

    if s is None:
        return None
    m = re.search(r"(18|19|20)\d{2}", str(s))
    return int(m.group(0)) if m else None


NEI = {"", "not enough information", "none", "null", "unknown", "n/a"}


def val(v):
    """5Pils uses the string 'not enough information' for missing answers."""
    if v is None:
        return None
    if isinstance(v, list):
        v = "; ".join(map(str, v))
    s = str(v).strip()
    return None if s.lower() in NEI else s


def build_ooc_pairs(recs: list[dict]) -> list[dict]:
    """Return (image, context, label) items for OOC detection. See module docstring.

    Only images where at least one dimension (date or location) is known for BOTH the
    claim and the truth are used, so the label is checkable from the annotation.
    """
    out = []
    for r in recs:
        r = dict(r)
        for k in ("claimed_date", "claimed_location", "date", "location", "motivation"):
            r[k] = val(r.get(k))
        comparable = (r["claimed_date"] and r["date"]) or (r["claimed_location"] and r["location"])
        has_claimed = bool(comparable)
        has_true = bool(comparable)
        if r.get("type_of_image") == "out-of-context" and has_claimed:
            out.append(
                {
                    "uid": r["uid"] + "-claimed",
                    "src_uid": r["uid"],
                    "image": r["abs_image_path"],
                    "claim": r.get("claim", ""),
                    "claimed_date": r.get("claimed_date"),
                    "claimed_location": r.get("claimed_location"),
                    "label": 1,
                    "true_date": r.get("date"),
                    "true_location": r.get("location"),
                    "fc_date": r.get("publication_date"),
                }
            )
            if has_true:
                out.append(
                    {
                        "uid": r["uid"] + "-true",
                        "src_uid": r["uid"],
                        "image": r["abs_image_path"],
                        "claim": _true_claim(r),
                        "claimed_date": r.get("date"),
                        "claimed_location": r.get("location"),
                        "label": 0,
                        "true_date": r.get("date"),
                        "true_location": r.get("location"),
                        "fc_date": r.get("publication_date"),
                    }
                )
    return out


def _true_claim(r: dict) -> str:
    parts = ["The image shows"]
    if r.get("motivation"):
        parts.append(str(r["motivation"]).rstrip("."))
    if r.get("location"):
        parts.append(f"in {r['location']}")
    if r.get("date"):
        parts.append(f"in {r['date']}")
    return " ".join(parts) + "."


def evidence_index(root: str | Path | None = None) -> dict[str, list[dict]]:
    """Map image_path -> list of reverse-image-search evidence (URL + scraped text if collected)."""
    root = Path(root) if root else fivepils_dir()
    urls = load_json(root / "dataset" / "retrieval_results" / "evidence_urls.json")
    scraped_p = path("processed", "5pils", "evidence_text.json")
    scraped = load_json(scraped_p) if scraped_p.exists() else {}
    idx: dict[str, list[dict]] = {}
    for e in urls:
        item = {"url": e["raw_url"], "image_urls": e.get("image_urls", [])}
        item.update(scraped.get(e["raw_url"], {}))
        idx.setdefault(e["image_path"], []).append(item)
    return idx
