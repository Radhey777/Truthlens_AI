#!/usr/bin/env python
"""Evaluate the OOC / temporal-context module on 5Pils (temporal test split).

Per image (cached as JSONL on Drive, resumable):
  1. VLM caption
  2. RIS evidence for this image (5Pils evidence URLs + scraped text/date), leakage-filtered
  3. ORIGINAL context recovered by the LLM from evidence only. The claim is NOT given to the
     LLM here, so the claimed (OOC=1) and true (OOC=0) pairs of an image get the same
     recovered context and the decision depends only on the comparison.
  4. no-RAG baseline: VLM guesses date/location from pixels
Then for every OOC pair: mismatch scores -> OOC detection metrics.

Metrics
  original date : year exact-match accuracy, |year error| <= 1 accuracy, coverage (non-null answers)
  original loc. : country match accuracy (gazetteer from 5Pils GeoNames file), token-containment match
  OOC detection : accuracy / F1 / AUC of max(date, location) mismatch at threshold, coverage
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.context.compare import country_of, date_mismatch, location_mismatch, parse_date  # noqa: E402
from truthlens.context.ooc import OOCModule, caption_image, filter_leakage  # noqa: E402
from truthlens.data import fivepils  # noqa: E402
from truthlens.eval.metrics import binary_metrics, plot_roc  # noqa: E402
from truthlens.schemas import EvidenceItem  # noqa: E402
from truthlens.utils import LOG, REPO_ROOT, RESULTS, RunLogger, load_config, path, save_json, set_seed  # noqa: E402


def evidence_for(rec, ev_idx) -> list[EvidenceItem]:
    out = []
    for e in ev_idx.get(rec["image_path"], []):
        if not e.get("ok"):
            continue
        out.append(EvidenceItem(text=(e.get("title") or "") + ". " + (e.get("text") or ""), source=e.get("sitename") or "",
                                url=e["url"], date=e.get("date"), origin="ris"))
    return out


def per_image(recs, cfg, cache_p):
    done = {}
    if cache_p.exists():
        for line in cache_p.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[d["uid"]] = d
    ev_idx = fivepils.evidence_index()
    mod = OOCModule(llm_model=cfg["llm_model"], vlm_model=cfg["vlm_model"], max_evidence=cfg["max_evidence"])
    with open(cache_p, "a", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            if r["uid"] in done:
                continue
            img = r["abs_image_path"]
            if not Path(img).exists():
                continue
            cap = caption_image(img, cfg["vlm_model"])
            ev = filter_leakage(evidence_for(r, ev_idx), factcheck_date=r["publication_date"],
                                drop_factcheck_sites=cfg["drop_factcheck_sites"], exclude_urls={r["URL"]})
            orig = mod.recover_original_context(cap.get("caption", ""), "", ev[: cfg["max_evidence"]])
            base = mod.no_rag_baseline(img, "") if cfg.get("run_no_rag_baseline", True) else {}
            d = {"uid": r["uid"], "caption": cap, "n_evidence": len(ev), "evidence_dates": [e.date for e in ev[: cfg["max_evidence"]]],
                 "rag": orig, "no_rag": base}
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
            f.flush()
            done[r["uid"]] = d
            if i % 20 == 0:
                LOG.info("5Pils OOC: %d/%d images", len(done), len(recs))
    return done


def score_context(pred_date, pred_loc, rec):
    t_date, t_loc = fivepils.val(rec.get("date")), fivepils.val(rec.get("location"))
    out = {}
    pd_, td = parse_date(pred_date), parse_date(t_date)
    if td:
        out["date_answered"] = pd_ is not None
        out["year_exact"] = bool(pd_ and pd_["year"] == td["year"])
        out["year_within1"] = bool(pd_ and abs(pd_["year"] - td["year"]) <= 1)
    if t_loc:
        out["loc_answered"] = bool(pred_loc)
        ct, cp = country_of(t_loc), country_of(pred_loc) if pred_loc else None
        if ct:
            out["country_match"] = bool(cp and cp == ct)
        lm = location_mismatch(pred_loc, t_loc) if pred_loc else None
        out["loc_match"] = bool(lm is not None and lm <= 0.25)
    return out


def agg(rows, key):
    v = [r[key] for r in rows if key in r]
    return {"acc": float(np.mean(v)) if v else None, "n": len(v)}


def rule_only(recs, cfg):
    """LLM-free, image-free temporal baseline: 'the image appears in evidence published before the claimed
    date'. Uses only the leakage-filtered RIS evidence dates. Also predicts the original date as the earliest
    evidence date and scores it against the annotation."""
    ev_idx = fivepils.evidence_index()
    by_uid = {r["uid"]: r for r in recs}
    filt = {}
    for r in recs:
        ev = filter_leakage(evidence_for(r, ev_idx), factcheck_date=r["publication_date"],
                            drop_factcheck_sites=cfg["drop_factcheck_sites"], exclude_urls={r["URL"]})
        filt[r["uid"]] = [e.date for e in ev]
    from truthlens.context.compare import evidence_predates_claim

    rows = []
    for u, dates in filt.items():
        _, earliest = evidence_predates_claim(None, dates)
        rows.append(score_context(earliest, None, by_uid[u]))
    res = {"method": "earliest_evidence_date_rule (no LLM, no image)", "split": cfg["split"], "images": len(recs),
           "images_with_dated_evidence": sum(bool([d for d in v if d]) for v in filt.values()),
           "original_date": {k: agg(rows, k) for k in ("date_answered", "year_exact", "year_within1")}}
    ys, ss, cov = [], [], []
    for p in fivepils.build_ooc_pairs(recs):
        if not p["claimed_date"]:
            continue  # rule only covers the date dimension
        s, _ = evidence_predates_claim(p["claimed_date"], filt[p["src_uid"]])
        ys.append(p["label"]); cov.append(s is not None); ss.append(0.5 if s is None else s)
    ys, ss, cov = np.array(ys), np.array(ss), np.array(cov)
    m = binary_metrics(ys, ss, cfg["mismatch_threshold"])
    mc = binary_metrics(ys[cov], ss[cov], cfg["mismatch_threshold"]) if cov.sum() > 10 else {}
    keys = ("n", "accuracy", "precision", "recall", "f1", "auc")
    res["ooc_date_pairs"] = {"pairs_with_claimed_date": int(len(ys)), "label_counts": {"ooc": int(ys.sum()), "true_ctx": int((1 - ys).sum())},
                             "coverage": float(cov.mean()), "all": {k: m.get(k) for k in keys},
                             "covered_only": {k: mc.get(k) for k in keys},
                             "covered_confusion_matrix": mc.get("confusion_matrix")}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ooc_5pils.yaml")
    ap.add_argument("--rule_only", action="store_true", help="LLM-free temporal baseline (runs on CPU, no images)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    recs = fivepils.load_split(cfg["split"])
    if cfg.get("max_items"):
        recs = recs[: cfg["max_items"]]
    if a.rule_only:
        log = RunLogger("ooc_5pils_rule_only", cfg)
        res = rule_only(recs, cfg)
        save_json(res, RESULTS / "metrics" / f"ooc_5pils_{cfg['split']}_rule_only.json")
        log.finish(res["ooc_date_pairs"])
        print(json.dumps(res, indent=2))
        return
    log = RunLogger("ooc_5pils", cfg)
    cache = path("processed", "5pils", f"ooc_{cfg['split']}_{cfg['llm_model'].replace(':', '_')}.jsonl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = per_image(recs, cfg, cache)
    by_uid = {r["uid"]: r for r in recs}
    res = {"split": cfg["split"], "images_processed": len(done), "images_total": len(recs), "context": {}, "ooc": {}}

    for method in ("rag", "no_rag"):
        rows = [score_context(d[method].get("original_date"), d[method].get("original_location"), by_uid[u]) for u, d in done.items() if d.get(method)]
        res["context"][method] = {k: agg(rows, k) for k in ("date_answered", "year_exact", "year_within1", "loc_answered", "country_match", "loc_match")}

    pairs = [p for p in fivepils.build_ooc_pairs(recs) if p["src_uid"] in done]
    curves = {}
    for method in ("rag", "no_rag"):
        ys, ss, cov = [], [], []
        for p in pairs:
            o = done[p["src_uid"]][method] or {}
            dm = date_mismatch(p["claimed_date"], o.get("original_date"))
            if method == "rag":  # temporal impossibility from evidence dates
                from truthlens.context.compare import evidence_predates_claim

                pre, _ = evidence_predates_claim(p["claimed_date"], done[p["src_uid"]]["evidence_dates"])
                if pre is not None:
                    dm = pre if dm is None else max(dm, pre)
            lm = location_mismatch(p["claimed_location"], o.get("original_location"))
            sc = [x for x in (dm, lm) if x is not None]
            cov.append(bool(sc))
            ys.append(p["label"])
            ss.append(max(sc) if sc else 0.5)  # undecidable -> neutral score
        ys, ss = np.array(ys), np.array(ss)
        m = binary_metrics(ys, ss, cfg["mismatch_threshold"])
        covered = np.array(cov)
        mc = binary_metrics(ys[covered], ss[covered], cfg["mismatch_threshold"]) if covered.sum() > 10 else {}
        res["ooc"][method] = {"all": {k: m.get(k) for k in ("n", "accuracy", "precision", "recall", "f1", "auc")},
                              "coverage": float(covered.mean()) if len(covered) else 0.0,
                              "covered_only": {k: mc.get(k) for k in ("n", "accuracy", "precision", "recall", "f1", "auc")}}
        if len(set(ys)) == 2:
            curves[f"{'with RAG' if method == 'rag' else 'no RAG (VLM only)'}"] = (ys, ss)
    if curves:
        plot_roc(curves, RESULTS / "figures" / f"roc_ooc_5pils_{cfg['split']}.png", "5Pils OOC detection")
    res["evidence"] = {"mean_evidence_after_filter": float(np.mean([d["n_evidence"] for d in done.values()])) if done else 0,
                       "images_with_zero_evidence": int(sum(d["n_evidence"] == 0 for d in done.values()))}
    save_json(res, RESULTS / "metrics" / f"ooc_5pils_{cfg['split']}.json")
    log.finish(res["ooc"])
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
