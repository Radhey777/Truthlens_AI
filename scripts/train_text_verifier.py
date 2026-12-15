#!/usr/bin/env python
"""Fine-tune the multilingual claim verifier and report overall + per-language metrics.

Uses IndicClaimBuster when available (train.xlsx + gold-evidence test sets per language),
otherwise X-FACT (train / dev / test / ood / zeroshot). Results that come from the X-FACT
fallback are tagged `fallback: true` and must be re-run once IndicClaimBuster arrives.

  python scripts/train_text_verifier.py --config configs/text_verifier.yaml
  python scripts/train_text_verifier.py --config configs/text_verifier.yaml --eval_only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.eval.metrics import classification_metrics, plot_confusion  # noqa: E402
from truthlens.text.normalize import normalize_text  # noqa: E402
from truthlens.text.verifier import L2I, LABELS, ClaimVerifier, build_input  # noqa: E402
from truthlens.utils import LOG, REPO_ROOT, RESULTS, RunLogger, load_config, path, save_json, set_seed  # noqa: E402


def xfact_pairs(split, cfg):
    from truthlens.data import xfact

    # English (PolitiFact) exists only in X-FACT train; hold out a seeded fraction as an English test set.
    frac = float(cfg.get("en_holdout_frac", 0) or 0)
    src = "train" if split == "test_en" else split
    df = xfact.map_labels(xfact.load_split(src, cfg.get("including_en", True)), cfg.get("misleading_to", "REFUTES"))
    if frac and src == "train":
        import numpy as np

        en_idx = df.index[df.language == "en"].to_numpy()
        rng = np.random.RandomState(cfg.get("seed", 42))
        hold = set(rng.choice(en_idx, int(len(en_idx) * frac), replace=False).tolist())
        df = df.loc[sorted(hold)] if split == "test_en" else df.drop(index=list(hold))
    recs = xfact.to_records(df, drop_factcheck=cfg.get("drop_factcheck_snippets", True))
    pairs, labels, langs = [], [], []
    for r in recs:
        meta = None
        if cfg.get("use_metadata", True):
            meta = f"claimant: {r['claimant']} | site: {r['site']} | date: {r['claim_date'] or r['review_date']}"
        pairs.append(build_input(normalize_text(r["claim"]), [normalize_text(e["text"]) for e in r["evidence"]], meta))
        labels.append(r["label"])
        langs.append(r["language"])
    return pairs, labels, langs


def icb_pairs(split, cfg):
    from truthlens.data import indicclaimbuster as icb

    if split == "train":
        df = icb.load_train()
        dfs = [df]
    else:
        dfs = [icb.load_test(l) for l in icb.TEST_LANGS]
    pairs, labels, langs = [], [], []
    for df in dfs:
        for _, r in df.iterrows():
            pairs.append(build_input(normalize_text(r.claim), [normalize_text(str(r.evidence))]))
            labels.append(r.label)
            langs.append(r.language)
    return pairs, labels, langs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/text_verifier.yaml")
    ap.add_argument("--eval_only", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    from truthlens.data import indicclaimbuster as icb

    use_icb = cfg.get("dataset") == "indicclaimbuster" or icb.is_available()
    ds = "indicclaimbuster" if use_icb else "xfact"
    get = icb_pairs if use_icb else xfact_pairs
    log = RunLogger(f"text_verifier_{ds}", cfg)
    ckpt_dir = path(cfg["ckpt_dir"], ds)
    tr_p, tr_y, _ = get("train", cfg)
    if use_icb:  # carve a dev set from train (seeded)
        rng = np.random.RandomState(cfg["seed"])
        idx = rng.permutation(len(tr_p))
        nd = max(200, len(idx) // 10)
        dv_p, dv_y = [tr_p[i] for i in idx[:nd]], [tr_y[i] for i in idx[:nd]]
        tr_p, tr_y = [tr_p[i] for i in idx[nd:]], [tr_y[i] for i in idx[nd:]]
        eval_splits = ["test"]
    else:
        dv_p, dv_y, _ = get("dev", cfg)
        eval_splits = ["test", "ood", "zeroshot"] + (["test_en"] if cfg.get("en_holdout_frac") else [])
    keep = [i for i, y in enumerate(tr_y) if y in L2I]
    tr_p, tr_y = [tr_p[i] for i in keep], [tr_y[i] for i in keep]
    if cfg.get("max_train"):
        rng = np.random.RandomState(cfg["seed"])
        sel = rng.choice(len(tr_p), min(cfg["max_train"], len(tr_p)), replace=False)
        tr_p, tr_y = [tr_p[i] for i in sel], [tr_y[i] for i in sel]
    LOG.info("dataset=%s train=%d dev=%d", ds, len(tr_p), len(dv_p))

    v = ClaimVerifier(cfg["model_name"], cfg["max_length"], ckpt_dir)
    if not a.eval_only:
        v.train(tr_p, tr_y, dv_p, dv_y, epochs=cfg["epochs"], lr=cfg["lr"], batch_size=cfg["batch_size"],
                grad_accum=cfg["grad_accum"], fp16=cfg["fp16"], seed=cfg["seed"])
    v = ClaimVerifier.from_checkpoint(ckpt_dir / "best", cfg["max_length"])

    results = {"dataset": ds, "fallback": not use_icb, "model": cfg["model_name"], "train_size": len(tr_p), "splits": {}}
    for sp in eval_splits:
        p, y, langs = (get(sp, cfg))
        keep = [i for i, t in enumerate(y) if t in L2I]
        p, y, langs = [p[i] for i in keep], [y[i] for i in keep], [langs[i] for i in keep]
        probs = v.predict_proba(p)
        yt = np.array([L2I[t] for t in y])
        m = classification_metrics(yt, probs.argmax(1), probs, labels=LABELS)
        m["per_language"] = {}
        for l in sorted(set(langs)):
            ii = [i for i, x in enumerate(langs) if x == l]
            if len(ii) >= 20:
                mm = classification_metrics(yt[ii], probs[ii].argmax(1), None, labels=LABELS)
                m["per_language"][l] = {"n": mm["n"], "accuracy": mm["accuracy"], "macro_f1": mm["macro_f1"]}
        # majority-class baseline for context
        maj = np.bincount([L2I[t] for t in tr_y], minlength=3).argmax()
        m["majority_baseline"] = classification_metrics(yt, np.full_like(yt, maj), None, labels=LABELS)["macro_f1"]
        results["splits"][sp] = m
        pred_p = path("preds", f"text_{ds}_{sp}.npz")
        pred_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_p, probs=probs, y=yt, langs=np.array(langs))
        plot_confusion(m["confusion_matrix"], LABELS, RESULTS / "figures" / f"cm_text_{ds}_{sp}.png",
                       f"Claim verifier ({ds} {sp})")
        LOG.info("%s: acc=%.4f macroF1=%.4f", sp, m["accuracy"], m["macro_f1"])
    save_json(results, RESULTS / "metrics" / f"text_verifier_{ds}.json")
    log.finish({k: {"acc": v_["accuracy"], "macro_f1": v_["macro_f1"]} for k, v_ in results["splits"].items()})


if __name__ == "__main__":
    main()
