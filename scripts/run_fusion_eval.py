#!/usr/bin/env python
"""Combined 4-verdict evaluation set, rule vs learned fusion, calibration, ablations.

No single dataset carries all four verdicts, so we assemble one from module outputs saved by
the earlier phases (results/preds, 5Pils OOC cache). LABEL MAPPING (documented for the paper):

  source                                   modality      -> verdict
  5Pils OOC image + CLAIMED context        image+text    -> Misleading
  5Pils OOC image + TRUE context           image+text    -> Supported
  GenImage AI image (test, SD v1.4)        image         -> Contradicted
  GenImage real image (test)               image         -> Supported   (authentic photo, no claim to refute)
  deepfake video (Celeb-DF / SDFVD test)   video         -> Contradicted
  real video                               video         -> Supported
  X-FACT test SUPPORTS (with evidence)     text          -> Supported
  X-FACT test REFUTES  (with evidence)     text          -> Contradicted
  X-FACT test claim with evidence REMOVED  text          -> Insufficient Evidence
  X-FACT test NOT_ENOUGH_INFO              text          -> Insufficient Evidence

Caveat (state in the paper): modality presence correlates with the verdict in this composite;
we therefore also report fusion WITHOUT the has_* indicator features, and per-source accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens import VERDICTS  # noqa: E402
from truthlens.context.compare import date_mismatch, evidence_predates_claim, location_mismatch  # noqa: E402
from truthlens.data import fivepils  # noqa: E402
from truthlens.eval.metrics import classification_metrics, expected_calibration_error, plot_confusion, plot_reliability  # noqa: E402
from truthlens.fusion.features import FEATURE_NAMES, drop_groups, to_vector  # noqa: E402
from truthlens.fusion.learned import LearnedFusion  # noqa: E402
from truthlens.fusion.rules import rule_fusion  # noqa: E402
from truthlens.fusion.calibration import entropy  # noqa: E402
from truthlens.schemas import ModuleScores  # noqa: E402
from truthlens.utils import LOG, REPO_ROOT, RESULTS, RunLogger, load_config, path, save_json, set_seed  # noqa: E402

V = {v: i for i, v in enumerate(VERDICTS)}


def ai_probs_for_5pils(split) -> dict:
    """Run the trained AI-image detector on 5Pils images (real photos) so the Misleading/Supported
    items carry a realistic forensic score. Cached in preds/."""
    f = path("preds", f"aigen_5pils_{split}.json")
    if f.exists():
        return json.loads(f.read_text())
    head = path("checkpoints", "aigen", "clip_mlp_sdv14.pt")
    if not head.exists():
        return {}
    from truthlens.image.aigen import AIImageDetector
    from truthlens.data.genimage import jpeg_debias
    from PIL import Image

    det = AIImageDetector(head)
    out = {}
    for r in fivepils.load_split(split):
        p = r["abs_image_path"]
        if Path(p).exists():
            out[p] = det.predict(jpeg_debias(Image.open(p).convert("RGB")))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def items_5pils(split="test", llm_tag="qwen2.5_7b-instruct-q4_K_M"):
    cache = path("processed", "5pils", f"ooc_{split}_{llm_tag}.jsonl")
    if not cache.exists():
        LOG.warning("no 5Pils OOC cache (%s); skipping", cache)
        return []
    done = {json.loads(l)["uid"]: json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines()}
    aig = ai_probs_for_5pils(split)
    out = []
    for p in fivepils.build_ooc_pairs(fivepils.load_split(split)):
        d = done.get(p["src_uid"])
        if not d:
            continue
        o = d["rag"]
        dm = date_mismatch(p["claimed_date"], o.get("original_date"))
        pre, _ = evidence_predates_claim(p["claimed_date"], d["evidence_dates"])
        if pre is not None:
            dm = pre if dm is None else max(dm, pre)
        s = ModuleScores(date_mismatch=dm, location_mismatch=location_mismatch(p["claimed_location"], o.get("original_location")),
                         n_evidence=d["n_evidence"], ai_generated_prob=aig.get(p["image"]))
        out.append((s, V["Misleading"] if p["label"] == 1 else V["Supported"], "5pils_" + ("claimed" if p["label"] else "true")))
    return out


def items_aigen(gen="stable_diffusion_v_1_4"):
    f = path("preds", f"aigen_{gen}_clean.npz")
    if not f.exists():
        LOG.warning("no AI-image predictions (%s); skipping", f)
        return []
    d = np.load(f, allow_pickle=True)
    return [(ModuleScores(ai_generated_prob=float(p), uncertainty={"media": entropy([1 - p, p])}),
             V["Contradicted"] if y == 1 else V["Supported"], "genimage_" + ("ai" if y else "real")) for p, y in zip(d["p"], d["y"])]


def items_video():
    out = []
    for ds in ("celebdf", "sdfvd"):
        f = path("preds", f"video_{ds}.npz")
        if f.exists():
            d = np.load(f, allow_pickle=True)
            out += [(ModuleScores(manipulation_prob=float(p), uncertainty={"media": entropy([1 - p, p])}),
                     V["Contradicted"] if y == 1 else V["Supported"], f"{ds}_" + ("fake" if y else "real")) for y, p in zip(d["y"], d["p_mean"])]
            break
    return out


def items_text(max_n=1500, seed=42):
    out = []
    for ds in ("indicclaimbuster", "xfact"):
        f = path("preds", f"text_{ds}_test.npz")
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=True)
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(d["y"]))[:max_n]
        for i in idx:
            p, y = d["probs"][i], int(d["y"][i])
            s = ModuleScores(support_prob=float(p[0]), refute_prob=float(p[1]), nei_prob=float(p[2]), n_evidence=5,
                             uncertainty={"text": entropy(p)})
            out.append((s, {0: V["Supported"], 1: V["Contradicted"], 2: V["Insufficient Evidence"]}[y], f"{ds}_{['sup', 'ref', 'nei'][y]}"))
        # evidence removed: the retriever found nothing -> verifier not run, n_evidence = 0
        for i in idx[: max_n // 4]:
            out.append((ModuleScores(n_evidence=0), V["Insufficient Evidence"], f"{ds}_noevidence"))
        break
    return out


def evaluate(pred, y, src, probs=None):
    m = classification_metrics(y, pred, probs, labels=list(VERDICTS))
    per = {}
    for s in sorted(set(src)):
        ii = [i for i, x in enumerate(src) if x == s]
        per[s] = {"n": len(ii), "accuracy": float(np.mean(np.asarray(pred)[ii] == np.asarray(y)[ii]))}
    m["per_source"] = per
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/fusion.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    log = RunLogger("fusion_combined", cfg)
    items = items_5pils() + items_aigen() + items_video() + items_text()
    if len(items) < 50:
        sys.exit("combined set too small: run phases 2-5 first (see RESULTS.md status table)")
    S = [s for s, _, _ in items]
    y = np.array([v for _, v, _ in items])
    src = [x for _, _, x in items]
    rng = np.random.RandomState(cfg["seed"])
    # stratified split by source: 70% fit / 30% test (dev for calibration carved from fit)
    test_idx, fit_idx = [], []
    for s in sorted(set(src)):
        ii = [i for i, x in enumerate(src) if x == s]
        rng.shuffle(ii)
        k = int(len(ii) * cfg["dev_frac"])
        test_idx += ii[:k]
        fit_idx += ii[k:]
    rng.shuffle(fit_idx)
    cal_idx, tr_idx = fit_idx[: len(fit_idx) // 4], fit_idx[len(fit_idx) // 4 :]
    res = {"n_items": len(items), "by_source": {s: src.count(s) for s in sorted(set(src))},
           "label_counts": {VERDICTS[k]: int((y == k).sum()) for k in range(4)}, "n_test": len(test_idx), "systems": {}}

    def run_variant(name, groups=frozenset(), mask_indicators=False):
        Ss = [drop_groups(s, set(groups)) for s in S]
        X = np.stack([to_vector(s) for s in Ss])
        if mask_indicators:
            keep = [i for i, n in enumerate(FEATURE_NAMES) if not n.startswith("has_")]
            X = X[:, keep]
        # rule-based
        rp = np.array([V[rule_fusion(s)[0]] for s in Ss])
        res["systems"][f"rules{name}"] = evaluate(rp[test_idx], y[test_idx], [src[i] for i in test_idx])
        # learned
        for kind in cfg["kinds"]:
            lf = LearnedFusion(kind, seed=cfg["seed"]).fit(X[tr_idx], y[tr_idx])
            p_unc = lf.predict_proba(X[test_idx], calibrated=False)
            T = lf.calibrate(X[cal_idx], y[cal_idx])
            th, _ = lf.tune_abstention(X[cal_idx], y[cal_idx], np.linspace(*cfg["abstain_grid"]))
            p_cal = lf.predict_proba(X[test_idx])
            pred = lf.predict(X[test_idx])
            m = evaluate(pred, y[test_idx], [src[i] for i in test_idx], p_cal)
            pa = p_unc.argmax(1)
            m["temperature"], m["abstain_threshold"] = T, th
            m["ece_before"] = expected_calibration_error(p_unc.max(1), lf.classes_[pa] == y[test_idx])
            m["ece_after"] = expected_calibration_error(p_cal.max(1), lf.classes_[p_cal.argmax(1)] == y[test_idx])
            res["systems"][f"learned_{kind}{name}"] = m
            if name == "" and kind == "logreg":
                lf.save(path("checkpoints", "fusion", "learned_logreg.pkl"))
                plot_reliability({"before T-scaling": (p_unc.max(1), lf.classes_[pa] == y[test_idx]),
                                  "after T-scaling": (p_cal.max(1), lf.classes_[p_cal.argmax(1)] == y[test_idx])},
                                 RESULTS / "figures" / "reliability_fusion.png", "Fusion calibration")
                plot_confusion(m["confusion_matrix"], list(VERDICTS), RESULTS / "figures" / "cm_fusion_learned.png", "Learned fusion (combined set)")

    run_variant("")                                   # full system
    run_variant("_no_rag", {"rag"})                   # without retrieval-based signals
    run_variant("_no_forensic", {"forensic"})         # without AI-image / deepfake detectors
    run_variant("_no_text", {"text"})                 # without claim verifier
    run_variant("_no_indicators", mask_indicators=True)
    # single best module (no fusion): each module alone mapped to a verdict by its own threshold
    singles = {}
    for name, fn in {
        "ai_image_only": lambda s: "Contradicted" if (s.ai_generated_prob or 0) >= 0.5 else "Supported",
        "deepfake_only": lambda s: "Contradicted" if (s.manipulation_prob or 0) >= 0.5 else "Supported",
        "ooc_only": lambda s: "Misleading" if max([x for x in (s.date_mismatch, s.location_mismatch) if x is not None] or [0]) >= 0.6 else "Supported",
        "verifier_only": lambda s: ["Supported", "Contradicted", "Insufficient Evidence"][int(np.argmax([s.support_prob or 0, s.refute_prob or 0, s.nei_prob or 0]))] if s.support_prob is not None else "Insufficient Evidence",
    }.items():
        pred = np.array([V[fn(S[i])] for i in test_idx])
        singles[name] = evaluate(pred, y[test_idx], [src[i] for i in test_idx])
    res["systems"].update({f"single:{k}": v for k, v in singles.items()})
    summary = {k: {"accuracy": round(v["accuracy"], 4), "macro_f1": round(v["macro_f1"], 4)} for k, v in res["systems"].items()}
    res["summary"] = summary
    save_json(res, RESULTS / "metrics" / "fusion_combined.json")
    log.finish(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
