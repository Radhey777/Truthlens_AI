#!/usr/bin/env python
"""CPU baseline for the claim verifier: char n-gram TF-IDF over (claim [+ metadata] + evidence) -> LogReg.

Same data, label mapping and leakage control as train_text_verifier.py, so the XLM-R model can be
compared against it. Also reports majority-class and claim-only variants.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.eval.metrics import classification_metrics  # noqa: E402
from truthlens.text.verifier import L2I, LABELS  # noqa: E402
from truthlens.utils import RESULTS, RunLogger, load_config, save_json, set_seed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_text_verifier import xfact_pairs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/text_verifier.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    log = RunLogger("text_tfidf_baseline_xfact", cfg)
    tr_p, tr_y, _ = xfact_pairs("train", cfg)
    dv_p, dv_y, _ = xfact_pairs("dev", cfg)
    ytr = np.array([L2I[y] for y in tr_y])
    res = {"dataset": "xfact", "fallback": True, "train_size": len(tr_p), "variants": {}}
    for variant, fmt in {"claim+metadata": lambda p: p[0], "claim+metadata+evidence": lambda p: p[0] + " || " + p[1]}.items():
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=300000, sublinear_tf=True)
        Xtr = vec.fit_transform([fmt(p) for p in tr_p])
        best = None
        for C in (0.3, 1.0, 3.0):  # tuned on dev macro-F1
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
            clf.fit(Xtr, ytr)
            pd_ = clf.predict(vec.transform([fmt(p) for p in dv_p]))
            f = classification_metrics([L2I[y] for y in dv_y], pd_, labels=LABELS)["macro_f1"]
            if best is None or f > best[0]:
                best = (f, C, clf)
        _, C, clf = best
        out = {"C": C, "dev_macro_f1": best[0], "splits": {}}
        for sp in ("test", "ood", "zeroshot"):
            p, y, langs = xfact_pairs(sp, cfg)
            yt = np.array([L2I[t] for t in y])
            prob = clf.predict_proba(vec.transform([fmt(x) for x in p]))
            m = classification_metrics(yt, prob.argmax(1), prob, labels=LABELS)
            m["per_language"] = {}
            for l in sorted(set(langs)):
                ii = [i for i, x in enumerate(langs) if x == l]
                if len(ii) >= 20:
                    mm = classification_metrics(yt[ii], prob[ii].argmax(1), labels=LABELS)
                    m["per_language"][l] = {"n": mm["n"], "accuracy": round(mm["accuracy"], 4), "macro_f1": round(mm["macro_f1"], 4)}
            maj = np.bincount(ytr, minlength=3).argmax()
            m["majority_macro_f1"] = classification_metrics(yt, np.full_like(yt, maj), labels=LABELS)["macro_f1"]
            m["majority_accuracy"] = float((yt == maj).mean())
            out["splits"][sp] = m
        res["variants"][variant] = out
        print(variant, {sp: (round(v["accuracy"], 4), round(v["macro_f1"], 4)) for sp, v in out["splits"].items()})
    save_json(res, RESULTS / "metrics" / "text_tfidf_baseline_xfact.json")
    log.finish({v: {sp: {"acc": d["accuracy"], "macro_f1": d["macro_f1"]} for sp, d in o["splits"].items()} for v, o in res["variants"].items()})


if __name__ == "__main__":
    main()
