"""Frame-level deepfake classifier: EfficientNet-B0 (torchvision, ImageNet-1k weights) fine-tuned on face crops.

Video score = aggregation of frame probabilities (mean, or mean of top-k).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import LOG, get_device, set_seed


def build_model():
    import torch
    import torchvision

    m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 1)
    return m


def _transforms(train: bool, size: int = 224):
    from torchvision import transforms as T

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:  # augmentations named in the paper: flip, rotation, brightness
        return T.Compose([T.ToPILImage(), T.RandomHorizontalFlip(), T.RandomRotation(10),
                          T.ColorJitter(brightness=0.2, contrast=0.1), T.Resize((size, size)), T.ToTensor(), norm])
    return T.Compose([T.ToPILImage(), T.Resize((size, size)), T.ToTensor(), norm])


def aggregate(frame_probs: np.ndarray, how: str = "mean", k: int = 4) -> float:
    if len(frame_probs) == 0:
        return float("nan")
    if how == "topk":
        return float(np.sort(frame_probs)[-min(k, len(frame_probs)):].mean())
    if how == "median":
        return float(np.median(frame_probs))
    return float(np.mean(frame_probs))


def train_frame_model(train_crops: list[tuple[np.ndarray, int]], val_crops: list[tuple[np.ndarray, int]], out_dir,
                      epochs: int = 8, batch_size: int = 32, lr: float = 2e-4, seed: int = 42, patience: int = 3):
    """train_crops: list of (crop uint8 HxWx3, label). Video-level splitting must be done by the caller."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    set_seed(seed)
    dev = get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class DS(Dataset):
        def __init__(self, items, tf):
            self.items, self.tf = items, tf

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            c, y = self.items[i]
            return self.tf(c), float(y)

    m = build_model().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(DS(train_crops, _transforms(True)), batch_size=batch_size, shuffle=True, generator=g, num_workers=2)
    vl = DataLoader(DS(val_crops, _transforms(False)), batch_size=64, num_workers=2)
    start, best, bad = 0, float("inf"), 0
    last = out_dir / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=dev, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, best, bad = st["epoch"] + 1, st["best"], st.get("bad", 0)
    hist = []
    for ep in range(start, epochs):
        m.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.float().to(dev)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = lossf(m(x).squeeze(-1).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y)
        sched.step()
        vloss = _eval_loss(m, vl, lossf, dev)
        hist.append({"epoch": ep, "train_loss": tot / len(tl.dataset), "val_loss": vloss})
        LOG.info("video ep %d %s", ep, hist[-1])
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            torch.save(m.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best, "bad": bad}, last)
        if bad >= patience:
            break
    m.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev))
    return m, hist


def _eval_loss(m, loader, lossf, dev):
    import torch

    m.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            z = m(x.to(dev)).squeeze(-1).float()
            tot += lossf(z, y.float().to(dev)).item() * len(y)
            n += len(y)
    return tot / max(n, 1)


def predict_frames(m, crops: np.ndarray, batch_size: int = 64) -> np.ndarray:
    import torch

    dev = next(m.parameters()).device
    tf = _transforms(False)
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch_size):
            x = torch.stack([tf(c) for c in crops[i : i + batch_size]]).to(dev)
            out.append(torch.sigmoid(m(x).squeeze(-1).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


class DeepfakeVideoDetector:
    def __init__(self, ckpt: str | Path, n_frames: int = 16, agg: str = "mean"):
        import torch

        from .faces import FaceCropper

        self.model = build_model()
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.model.to(get_device()).eval()
        self.cropper = FaceCropper()
        self.n_frames, self.agg = n_frames, agg

    def predict(self, video_path) -> dict:
        from .faces import extract_face_crops

        crops, rate = extract_face_crops(video_path, self.cropper, self.n_frames)
        fp = predict_frames(self.model, crops)
        return {"manipulation_prob": aggregate(fp, self.agg), "frame_probs": fp.tolist(), "face_rate": rate}
