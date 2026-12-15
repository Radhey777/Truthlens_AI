#!/usr/bin/env python
"""Build the DEMO knowledge base: previously fact-checked claims + 5Pils fact-checks + demo entries.

Each document is one fact-checked claim with its verdict (rating), source site and date, so a new
post that matches a known fact-check gets that fact-check as evidence ("previously fact-checked
claim retrieval", Pikuliak et al., EMNLP 2023). Indexed with BM25 + multilingual-E5 (cross-lingual).

  python scripts/build_demo_kb.py --out indexes/kb_demo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.retrieval import Doc, HybridRetriever  # noqa: E402
from truthlens.utils import LOG, path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kb import docs_demo  # noqa: E402


DEMO_LANGS = {"en", "hi", "ta", "bn", "mr", "pa", "gu"}  # English + Indian languages (keeps CPU indexing fast)


def xfact_claims(langs=DEMO_LANGS):
    from truthlens.data import xfact

    out, seen = [], set()
    for sp in xfact.SPLITS:
        df = xfact.load_split(sp, True)
        for _, r in df.iterrows():
            c = str(r["claim"]).strip()
            key = c.casefold()[:200]
            if not c or key in seen or r["label"] == "other" or (langs and r["language"] not in langs):
                continue
            seen.add(key)
            date = r.get("reviewDate") if r.get("reviewDate") not in (None, "", "none") else r.get("claimDate")
            date = None if date in (None, "", "none") else str(date)[:10]
            claimant = r.get("claimant") if r.get("claimant") not in (None, "", "none") else None
            text = f"Fact-checked claim: {c}" + (f" (claimed by {claimant})" if claimant else "") + f". Verdict by {r['site']}: {r['label']}."
            out.append(Doc(f"xfact-claim:{r['uid']}", text, {"source": r["site"], "url": "", "date": date,
                                                            "rating": r["label"], "claim": c, "lang": r["language"]}))
    return out


def fivepils_factchecks():
    from truthlens.data import fivepils

    out = []
    if not (fivepils.fivepils_dir() / "dataset" / "train.json").exists():
        return out
    v = fivepils.val
    for sp in ("train", "val", "test"):
        for r in fivepils.load_split(sp):
            rating = "out of context" if r["type_of_image"] == "out-of-context" else r["type_of_image"]
            text = (f"Fact-checked claim: {r['claim']} Verdict by {r['org']}: {rating}. Original context: "
                    f"date {v(r.get('date')) or 'unknown'}, location {v(r.get('location')) or 'unknown'}. {v(r.get('motivation')) or ''}")
            out.append(Doc(f"5pils:{r['uid']}", text, {"source": r["org"], "url": r["URL"], "date": r["publication_date"][:10],
                                                     "rating": rating, "claim": r["claim"]}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="indexes/kb_demo")
    ap.add_argument("--dense_model", default="intfloat/multilingual-e5-small")
    a = ap.parse_args()
    docs = docs_demo() + fivepils_factchecks() + xfact_claims()
    LOG.info("demo KB: %d fact-checked claims", len(docs))
    r = HybridRetriever(dense_model=a.dense_model).build(docs)
    r.save(path(a.out))
    LOG.info("saved to %s", path(a.out))
