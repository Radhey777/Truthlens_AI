#!/usr/bin/env python
"""Deepfake video module: face crops -> EfficientNet-B0 -> frame & video level metrics.

Celeb-DF v2 if present under $TRUTHLENS_DATA/raw/celeb-df-v2, else SDFVD (fallback; results
tagged `fallback: true`). Splits are by VIDEO (and by identity/source id), never by frame.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.data.videos import celebdf_splits, sdfvd_splits  # noqa: E402
from truthlens.eval.metrics import binary_metrics, plot_confusion, plot_roc  # noqa: E402
from truthlens.utils import LOG, REPO_ROOT, RESULTS, RunLogger, load_config, path, save_json, set_seed  # noqa: E402
from truthlens.video.faces import FaceCropper, extract_face_crops  # noqa: E402
from truthlens.video.model import aggregate, predict_frames, train_frame_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/video.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    cdf = path("raw", "celeb-df-v2")
    if cfg["dataset"] == "celebdf" and (cdf / "List_of_testing_videos.txt").exists():
        ds, sp = "celebdf", celebdf_splits(cdf, seed=cfg["seed"])
    else:
        ds, sp = "sdfvd", sdfvd_splits(path("raw", "sdfvd"), seed=cfg["seed"])
    log = RunLogger(f"video_{ds}", cfg)
    LOG.info("%s split sizes: %s", ds, {k: len(v) for k, v in sp.items()})
    cropper = FaceCropper()
    cache = path("processed", "faces", ds)

    def crops(items, n):
        out, rates = [], []
        for p, y in items:
            c, r = extract_face_crops(p, cropper, n, cache)
            rates.append(r)
            out += [(x, y) for x in c]
        return out, float(np.mean(rates)) if rates else 0.0

    tr, r_tr = crops(sp["train"], cfg["n_frames_train"])
    va, _ = crops(sp["val"], cfg["n_frames_train"])
    model, hist = train_frame_model(tr, va, path("checkpoints", "video", ds), epochs=cfg["epochs"],
                                    batch_size=cfg["batch_size"], lr=cfg["lr"], seed=cfg["seed"])
    import shutil

    shutil.copy(path("checkpoints", "video", ds, "best.pt"), path("checkpoints", "video", "best.pt"))
    fy, fp, vids = [], [], []
    for p, y in sp["test"]:
        c, rate = extract_face_crops(p, cropper, cfg["n_frames_test"], cache)
        pr = predict_frames(model, c)
        fy += [y] * len(pr)
        fp += pr.tolist()
        vids.append((y, pr, rate))
    np.savez_compressed(path("preds", mkdir=True) / f"video_{ds}.npz", y=np.array([y for y, _, _ in vids]),
                        p_mean=np.array([aggregate(pr, "mean") for _, pr, _ in vids]), paths=np.array([p for p, _ in sp["test"]]))
    res = {"dataset": ds, "fallback": ds != "celebdf", "splits": {k: len(v) for k, v in sp.items()},
           "frames_train": len(tr), "face_detect_rate_train": r_tr, "detector": cropper.backend, "history": hist,
           "frame_level": {k: v for k, v in binary_metrics(fy, fp).items() if k in ("n", "accuracy", "precision", "recall", "f1", "auc")},
           "video_level": {}}
    curves = {"frame-level": (np.array(fy), np.array(fp))}
    for how in cfg["aggregation"]:
        yv = np.array([y for y, _, _ in vids])
        sv = np.array([aggregate(pr, how) for _, pr, _ in vids])
        m = binary_metrics(yv, sv)
        res["video_level"][how] = {k: m[k] for k in ("n", "accuracy", "precision", "recall", "f1", "auc") if k in m}
        curves[f"video ({how})"] = (yv, sv)
        if how == "mean":
            plot_confusion(m["confusion_matrix"], ["real", "fake"], RESULTS / "figures" / f"cm_video_{ds}.png", f"Video-level ({ds})")
    plot_roc(curves, RESULTS / "figures" / f"roc_video_{ds}.png", f"Deepfake detection ({ds})")
    save_json(res, RESULTS / "metrics" / f"video_{ds}.json")
    log.finish({"frame": res["frame_level"], "video": res["video_level"]})


if __name__ == "__main__":
    main()
