#!/usr/bin/env python
"""AI-generated image detector: CLIP-probe (main) + ResNet-50 (baseline) + robustness.

  python scripts/train_aigen.py features   # CLIP features for train/val/test (+ perturbed test), cached on Drive
  python scripts/train_aigen.py probe      # train linear + MLP heads, in-/cross-generator + robustness tables
  python scripts/train_aigen.py resnet     # ResNet-50 baseline (end-to-end), same test sets
Image layout: $TRUTHLENS_DATA/raw/genimage/<generator>/{train,val}/{ai,nature} (see sample_genimage.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.data.genimage import jpeg_debias, list_images, sample_balanced  # noqa: E402
from truthlens.eval.metrics import binary_metrics, plot_confusion, plot_roc  # noqa: E402
from truthlens.image.robustness import PERTURBATIONS  # noqa: E402
from truthlens.utils import LOG, REPO_ROOT, RESULTS, RunLogger, load_config, path, save_json, set_seed  # noqa: E402

FEAT = lambda name: path("features", "aigen", f"{name}.npz")  # noqa: E731


def splits(cfg):
    g = cfg["train_generator"]
    tr = sample_balanced(g, "train", cfg["n_train_per_class"], cfg["seed"])
    # validation carved from the TRAIN folder (disjoint from the sampled train set) — GenImage 'val' is our test set
    rest_ai = [p for p in list_images(path("raw", "genimage", g, "train", "ai"))]
    used = {p for p, _ in tr}
    va = []
    import random

    rng = random.Random(cfg["seed"] + 1)
    for cls, lab in (("ai", 1), ("nature", 0)):
        cand = [str(p) for p in list_images(path("raw", "genimage", g, "train", cls)) if str(p) not in used]
        rng.shuffle(cand)
        va += [(p, lab) for p in cand[: cfg["n_val_per_class"]]]
    if len(va) < 2 * min(100, cfg["n_val_per_class"]):  # not enough extra downloaded: split train instead
        k = len(tr) // 10
        va, tr = tr[:k], tr[k:]
    del rest_ai
    tests = {}
    for gen in [g] + list(cfg.get("cross_generators", [])):
        try:
            tests[gen] = sample_balanced(gen, "val", cfg["n_test_per_class"], cfg["seed"])
        except FileNotFoundError:
            LOG.warning("test generator %s not downloaded; skipping", gen)
    cham = path("raw", "chameleon")
    if cham.exists():
        items = [(str(p), 0) for p in list_images(next(cham.rglob("0_real")))] + [(str(p), 1) for p in list_images(next(cham.rglob("1_fake")))]
        tests["Chameleon"] = items
    return tr, va, tests


def cmd_features(cfg):
    from truthlens.image.aigen import CLIPFeatures, extract_to_disk

    tr, va, tests = splits(cfg)
    ex = CLIPFeatures(cfg["clip_arch"], cfg["clip_pretrained"])
    pre = jpeg_debias if cfg.get("debias_jpeg", True) else None
    for name, items in [("train", tr), ("val", va)]:
        if not FEAT(name).exists():
            extract_to_disk([p for p, _ in items], [y for _, y in items], FEAT(name), ex, transform=pre)
    for gen, items in tests.items():
        for pert in (cfg["robustness"] if gen == cfg["train_generator"] else ["clean"]):
            f = FEAT(f"test_{gen}_{pert}")
            if f.exists():
                continue
            fn = PERTURBATIONS[pert]
            # always debias first (same preprocessing as training), then apply the perturbation
            tf = (lambda im, fn=fn: fn(jpeg_debias(im))) if pre else fn
            extract_to_disk([p for p, _ in items], [y for _, y in items], f, ex, transform=tf)


def _load(name):
    d = np.load(FEAT(name), allow_pickle=True)
    return d["X"], d["y"]


def cmd_probe(cfg):
    from truthlens.image.aigen import ProbeHead

    log = RunLogger("aigen_probe", cfg)
    Xtr, ytr = _load("train")
    Xva, yva = _load("val")
    res = {"train_size": int(len(ytr)), "val_size": int(len(yva)), "heads": {}}
    curves = {}
    for hidden in sorted({0, cfg.get("head_hidden", 512)}):
        name = "linear" if hidden == 0 else f"mlp{hidden}"
        h = ProbeHead(Xtr.shape[1], hidden).fit(Xtr, ytr, Xva, yva, seed=cfg["seed"])
        h.calibrate(Xva, yva)
        h.save(path("checkpoints", "aigen", f"clip_{name}_sdv14.pt"))
        r = {}
        for f in sorted(path("features", "aigen").glob("test_*.npz")):
            key = f.stem[len("test_"):]
            X, y = _load(f.stem)
            p = h.predict_proba(X)
            m = binary_metrics(y, p)
            r[key] = {k: m[k] for k in ("n", "accuracy", "precision", "recall", "f1", "auc") if k in m}
            r[key]["confusion_matrix"] = m["confusion_matrix"]
            if hidden == cfg.get("head_hidden", 512):
                np.savez_compressed(path("preds", mkdir=True) / f"aigen_{key}.npz", p=p, y=y,
                                    paths=np.load(f, allow_pickle=True)["paths"])
            if key.endswith("_clean"):
                curves[f"CLIP-{name} | {key[:-6]}"] = (y, p)
                plot_confusion(m["confusion_matrix"], ["real", "AI"], RESULTS / "figures" / f"cm_aigen_{name}_{key}.png", f"CLIP-{name}: {key}")
        res["heads"][name] = {"temperature": h.temperature, "results": r}
        LOG.info("%s: %s", name, {k: round(v["accuracy"], 4) for k, v in r.items()})
    if cfg.get("head_hidden", 512):
        import shutil

        shutil.copy(path("checkpoints", "aigen", f"clip_mlp{cfg['head_hidden']}_sdv14.pt"), path("checkpoints", "aigen", "clip_mlp_sdv14.pt"))
    plot_roc(curves, RESULTS / "figures" / "roc_aigen.png", "AI-generated image detection")
    save_json(res, RESULTS / "metrics" / "aigen_probe.json")
    log.finish({h: {k: v["accuracy"] for k, v in d["results"].items()} for h, d in res["heads"].items()})


def cmd_resnet(cfg):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T
    from PIL import Image

    from truthlens.image.aigen import predict_resnet, train_resnet50

    log = RunLogger("aigen_resnet50", cfg)
    tr, va, tests = splits(cfg)
    m = train_resnet50(tr, va, path("checkpoints", "aigen", "resnet50"), epochs=cfg["resnet_epochs"], batch_size=cfg["resnet_batch"], seed=cfg["seed"])
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    te = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])

    class DS(Dataset):
        def __init__(self, items, pert):
            self.items, self.pert = items, PERTURBATIONS[pert]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            p, y = self.items[i]
            im = Image.open(p).convert("RGB")
            if cfg.get("debias_jpeg", True):
                im = jpeg_debias(im)
            return te(self.pert(im)), y

    res = {}
    for gen, items in tests.items():
        for pert in (cfg["robustness"] if gen == cfg["train_generator"] else ["clean"]):
            p, y = predict_resnet(m, DataLoader(DS(items, pert), batch_size=64, num_workers=2))
            mm = binary_metrics(y, p)
            res[f"{gen}_{pert}"] = {k: mm[k] for k in ("n", "accuracy", "precision", "recall", "f1", "auc") if k in mm}
            LOG.info("resnet %s_%s acc=%.4f", gen, pert, mm["accuracy"])
    save_json(res, RESULTS / "metrics" / "aigen_resnet50.json")
    log.finish({k: v["accuracy"] for k, v in res.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "probe", "resnet"])
    ap.add_argument("--config", default="configs/aigen.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    {"features": cmd_features, "probe": cmd_probe, "resnet": cmd_resnet}[a.cmd](cfg)
