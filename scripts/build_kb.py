#!/usr/bin/env python
"""Build the evidence knowledge base (BM25 + dense FAISS) used by verify().

Sources (each optional, included if present):
  - IndicClaimBuster full_evidence_pool.xlsx
  - X-FACT evidence snippets (train + dev; test excluded by default to keep evaluation clean)
  - 5Pils fact-check metadata: claim + verified original context + FC article URL/date
    (train + val by default) and scraped reverse-image-search evidence text
  - data/demo_kb.jsonl: hand-written entries for the demo cases (each with a real source URL)

  python scripts/build_kb.py --out indexes/kb_main [--include_test]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.retrieval import Doc, HybridRetriever  # noqa: E402
from truthlens.retrieval.source_reliability import domain_of  # noqa: E402
from truthlens.utils import LOG, REPO_ROOT, path  # noqa: E402


def docs_icb():
    from truthlens.data import indicclaimbuster as icb

    if not icb.is_available():
        return []
    pool = icb.load_evidence_pool()
    return [Doc(f"icb:{r.doc_id}", r.text, {"source": "IndicClaimBuster pool"}) for r in pool.itertuples()]


def docs_xfact(splits):
    from truthlens.data import xfact

    out, seen = [], set()
    if not (xfact.xfact_dir(True) / "train.all.tsv").exists():
        return out
    for sp in splits:
        df = xfact.load_split(sp, True)
        for _, r in df.iterrows():
            for e in xfact.evidence_list(r):
                k = e["text"][:200]
                if k in seen:
                    continue
                seen.add(k)
                out.append(Doc(f"xfact:{r['uid']}:{e['rank']}", e["text"], {"source": domain_of(e["url"]), "url": e["url"], "lang": r["language"]}))
    return out


def docs_5pils(splits):
    from truthlens.data import fivepils

    out = []
    if not (fivepils.fivepils_dir() / "dataset" / "train.json").exists():
        return out
    ev = fivepils.evidence_index()
    for sp in splits:
        for r in fivepils.load_split(sp):
            v = fivepils.val
            txt = (f"Fact-check: {r['claim']} Verdict: {r['type_of_image']}. Original context: "
                   f"date {v(r.get('date')) or 'unknown'}, location {v(r.get('location')) or 'unknown'}, "
                   f"source {v(r.get('source')) or 'unknown'}. {v(r.get('motivation')) or ''}")
            out.append(Doc(f"5pils:{r['uid']}", txt, {"source": r["org"], "url": r["URL"], "date": r["publication_date"][:10],
                                                     "rating": "out of context" if r["type_of_image"] == "out-of-context" else r["type_of_image"]}))
            for j, e in enumerate(ev.get(r["image_path"], [])):
                if e.get("ok") and e.get("text"):
                    out.append(Doc(f"5pils-ev:{r['uid']}:{j}", (e.get("title") or "") + ". " + e["text"][:1500],
                                   {"source": e.get("sitename") or domain_of(e["url"]), "url": e["url"], "date": e.get("date")}))
    return out


def docs_demo():
    p = REPO_ROOT / "data" / "demo_kb.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Doc(d["id"], d["text"], {k: d.get(k) for k in ("source", "url", "date", "rating")}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="indexes/kb_main")
    ap.add_argument("--include_test", action="store_true")
    ap.add_argument("--dense_model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--no_dense", action="store_true")
    a = ap.parse_args()
    xs = ["train", "dev"] + (["test", "ood", "zeroshot"] if a.include_test else [])
    ps = ["train", "val"] + (["test"] if a.include_test else [])
    docs = docs_demo() + docs_icb() + docs_xfact(xs) + docs_5pils(ps)
    LOG.info("KB docs: %d", len(docs))
    r = HybridRetriever(dense_model=a.dense_model, use_dense=not a.no_dense).build(docs)
    r.save(path(a.out))
    LOG.info("saved KB to %s", path(a.out))
