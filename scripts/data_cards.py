#!/usr/bin/env python
"""Generate data cards (Markdown + JSON) for every dataset that is present.

Cards contain: size, columns, label distribution, languages, splits, license, cleaning applied.
All numbers are computed from the files on disk at run time.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.utils import REPO_ROOT, RESULTS, path, save_json  # noqa: E402

OUT = RESULTS / "data_cards"


def md_table(d: dict, k1="key", k2="count") -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in d.items())
    return f"| {k1} | {k2} |\n|---|---|\n{rows}\n"


def card_xfact():
    from truthlens.data import xfact

    if not (xfact.xfact_dir(True) / "train.all.tsv").exists():
        return None
    card = {"name": "X-FACT (including English / PolitiFact)", "source": "https://github.com/utahnlp/x-fact",
            "license": "MIT (code + data release); claims/snippets originate from fact-check sites",
            "citation": "Gupta & Srikumar, ACL-IJCNLP 2021", "splits": {}}
    cols = None
    for sp in xfact.SPLITS:
        df = xfact.load_split(sp, True)
        cols = list(df.columns[:-2])
        m = xfact.map_labels(df, "REFUTES")
        n_ev = df[[f"evidence_{i}" for i in range(1, 6)]].apply(lambda r: sum(bool(str(x).strip()) and str(x) != "none" for x in r), axis=1)
        fc_links = df[[f"link_{i}" for i in range(1, 6)]].apply(lambda r: sum(xfact.is_factcheck_url(str(x)) for x in r), axis=1)
        card["splits"][sp] = {
            "rows": len(df),
            "languages": int(df.language.nunique()),
            "language_counts": df.language.value_counts().to_dict(),
            "label_raw": df.label.value_counts().to_dict(),
            "label_3way(misleading->REFUTES, other dropped)": m.label3.value_counts().to_dict(),
            "rows_after_mapping": len(m),
            "hi_rows": int((df.language == "hi").sum()),
            "bn_rows": int((df.language == "bn").sum()),
            "mean_snippets_per_claim": round(float(n_ev.mean()), 2),
            "share_snippets_from_factcheck_domains": round(float(fc_links.sum() / max(n_ev.sum(), 1)), 3),
        }
    card["columns"] = cols
    card["cleaning"] = [
        "TSV read with QUOTE_NONE, all fields as strings; 'none' treated as missing",
        "7-way labels mapped to SUPPORTS/REFUTES/NOT_ENOUGH_INFO (see docs/label_mapping.md); label 'other' dropped",
        "Text normalisation (NFC, URL/emoji removal) applied at model input time, not to stored data",
        "Leakage control: snippets whose link is a known fact-check domain can be dropped (drop_factcheck_snippets)",
    ]
    card["notes"] = ["No Hinglish (code-mixed) data; Bengali appears only in the zero-shot split",
                     "Hindi (aajtak.in) has NO 'true'/'mostly true' claims in any split (train 845 = mostly false 397, false 325, partly true 123), "
                     "so under the 3-way mapping every Hindi claim is REFUTES: Hindi per-language scores on X-FACT are not informative. "
                     "Tamil (youturn.in) is the only Indic language with SUPPORTS examples.",
                     "Evidence = top-5 Google snippets for the claim text, not gold evidence"]
    return card


def card_5pils():
    from truthlens.data import fivepils

    root = fivepils.fivepils_dir()
    if not (root / "dataset" / "test.json").exists():
        return None
    card = {"name": "5Pils", "source": "https://github.com/UKPLab/5pils", "license": "Annotations CC-BY-SA-4.0; code Apache-2.0; images remain (c) original owners — not redistributed",
            "citation": "Tonglet, Moens & Gurevych, EMNLP 2024", "splits": {}}
    img_dir = root / "dataset" / "processed_img"
    have = {p.name for p in img_dir.glob("*")} if img_dir.exists() else set()
    for sp in ("train", "val", "test"):
        recs = fivepils.load_split(sp)
        dates = sorted(r["publication_date"][:10] for r in recs)
        pairs = fivepils.build_ooc_pairs(recs)
        card["splits"][sp] = {
            "images": len(recs),
            "fact_check_date_range": [dates[0], dates[-1]],
            "type_of_image": dict(collections.Counter(r["type_of_image"] for r in recs)),
            "org": dict(collections.Counter(r["org"] for r in recs)),
            "known_true_date": sum(fivepils.val(r.get("date")) is not None for r in recs),
            "known_true_location": sum(fivepils.val(r.get("location")) is not None for r in recs),
            "known_claimed_date": sum(fivepils.val(r.get("claimed_date")) is not None for r in recs),
            "known_claimed_location": sum(fivepils.val(r.get("claimed_location")) is not None for r in recs),
            "ooc_pairs": dict(collections.Counter(p["label"] for p in pairs)),
            "images_downloaded": sum(Path(r["image_path"]).name in have for r in recs),
        }
    from truthlens.utils import load_json

    ev = load_json(root / "dataset" / "retrieval_results" / "evidence_urls.json")
    per_img = collections.Counter(e["image_path"] for e in ev)
    card["ris_evidence"] = {"evidence_urls": len(ev), "unique_urls": len({e["raw_url"] for e in ev}), "images_with_evidence": len(per_img),
                            "mean_urls_per_image": round(len(ev) / max(len(per_img), 1), 2)}
    card["columns"] = list(recs[0].keys())
    card["cleaning"] = [
        "'not enough information' answers treated as missing",
        "Temporal split kept as released (train < val < test by fact-check publication date)",
        "OOC detection pairs: claimed context (label 1) vs true context (label 0) for out-of-context images with a comparable date or location",
        "Evidence filter at inference: fact-check domains removed; evidence dated after the fact-check article removed",
    ]
    return card


def card_icb():
    from truthlens.data import indicclaimbuster as icb

    if not icb.is_available():
        return {"name": "IndicClaimBuster", "status": "NOT AVAILABLE — zip password requested from authors",
                "source": "https://github.com/pritampal98/indic-claim-buster", "license": "see repository (academic use)"}
    card = {"name": "IndicClaimBuster", "source": "https://github.com/pritampal98/indic-claim-buster", "splits": {}}
    tr = icb.load_train()
    card["splits"]["train"] = {"rows": len(tr), "labels": tr.label.value_counts().to_dict(), "languages": tr.language.value_counts().to_dict()}
    for l in icb.TEST_LANGS:
        try:
            te = icb.load_test(l)
            card["splits"][f"test_{l}"] = {"rows": len(te), "labels": te.label.value_counts().to_dict()}
        except FileNotFoundError:
            pass
    pool = icb.load_evidence_pool()
    card["evidence_pool"] = len(pool)
    return card


def card_images(name, root):
    root = Path(root)
    if not root.exists():
        return None
    from truthlens.data.genimage import IMG_EXT

    out = {"name": name, "root": str(root), "splits": {}}
    for split_dir in sorted(p for p in root.rglob("*") if p.is_dir() and p.name in ("train", "val", "test")):
        counts = {}
        for cls in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            files = [f for f in cls.iterdir() if f.suffix.lower() in IMG_EXT]
            ext = collections.Counter(f.suffix.lower() for f in files)
            counts[cls.name] = {"n": len(files), "ext": dict(ext)}
        out["splits"][str(split_dir.relative_to(root))] = counts
    return out


def card_videos(name, root):
    root = Path(root)
    if not root.exists():
        return None
    vids = [p for p in root.rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov"}]
    return {"name": name, "root": str(root), "videos": len(vids), "by_folder": dict(collections.Counter(p.parent.name for p in vids))}


def write(card, slug):
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(card, OUT / f"{slug}.json")
    lines = [f"# Data card: {card['name']}", ""]
    for k in ("status", "source", "license", "citation"):
        if k in card:
            lines.append(f"- **{k}**: {card[k]}")
    if "columns" in card:
        lines.append(f"- **columns**: {', '.join(card['columns'])}")
    for sp, st in card.get("splits", {}).items():
        lines += ["", f"## Split: {sp}", ""]
        for k, v in st.items():
            lines.append(md_table(v, k, "count") if isinstance(v, dict) and len(v) > 3 else f"- {k}: {v}")
    for k in ("ris_evidence", "evidence_pool", "videos", "by_folder"):
        if k in card:
            lines += ["", f"- **{k}**: {card[k]}"]
    for k in ("cleaning", "notes"):
        if k in card:
            lines += ["", f"## {k.title()}", ""] + [f"- {x}" for x in card[k]]
    (OUT / f"{slug}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / f"{slug}.md")


if __name__ == "__main__":
    for slug, fn in [("xfact", card_xfact), ("5pils", card_5pils), ("indicclaimbuster", card_icb)]:
        c = fn()
        if c:
            write(c, slug)
    for slug, name, sub in [("genimage", "GenImage (sampled subset)", "genimage"), ("chameleon", "Chameleon", "chameleon")]:
        c = card_images(name, path("raw", sub))
        if c:
            c["license"] = "CC BY-NC-SA 4.0 (non-commercial)" if slug == "genimage" else "see AIDE repo (research only)"
            write(c, slug)
    for slug, name, sub in [("celebdf", "Celeb-DF v2", "celeb-df-v2"), ("sdfvd", "SDFVD", "sdfvd")]:
        c = card_videos(name, path("raw", sub))
        if c:
            c["license"] = "research-only (request form)" if slug == "celebdf" else "see dataset source"
            write(c, slug)
