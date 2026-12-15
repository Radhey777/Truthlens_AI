"""AI-generated image detection.

Main model (UnivFD-style, Ojha et al., CVPR 2023): frozen CLIP ViT-L/14 image encoder from
open_clip (OpenAI weights, general-purpose, not a deepfake detector) + a small trained head.
Features are extracted once and cached to Drive as .npy, so head training takes seconds.

Baseline: torchvision ResNet-50 (ImageNet-1k weights) fine-tuned end-to-end.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import LOG, get_device, set_seed

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".JPEG", ".PNG", ".JPG"}


# ---------------------------------------------------------------- feature extraction
class CLIPFeatures:
    def __init__(self, arch: str = "ViT-L-14", pretrained: str = "openai", device: str | None = None):
        import open_clip

        self.device = device or get_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=self.device)
        self.model.eval()
        # only the image tower is used: drop the text tower to save ~0.5 GB of RAM
        for name in ("transformer", "token_embedding", "ln_final", "positional_embedding", "text_projection"):
            try:
                setattr(self.model, name, None)
            except Exception:
                pass
        import gc

        gc.collect()
        self.arch, self.pretrained = arch, pretrained

    def __call__(self, images, batch_size: int = 64) -> np.ndarray:
        """images: list of PIL images or paths."""
        import torch
        from PIL import Image

        feats = []
        for i in range(0, len(images), batch_size):
            batch = []
            for im in images[i : i + batch_size]:
                if not hasattr(im, "convert"):
                    im = Image.open(im)
                batch.append(self.preprocess(im.convert("RGB")))
            x = torch.stack(batch).to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                f = self.model.encode_image(x).float()
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(feats).astype("float32")


def extract_to_disk(paths: list[str], labels: list[int], out_npz: str | Path, extractor: CLIPFeatures | None = None,
                    batch_size: int = 64, chunk: int = 2048, transform=None):
    """Resumable feature extraction: writes chunk files, then merges into one .npz."""
    from PIL import Image

    out_npz = Path(out_npz)
    chunk_dir = out_npz.with_suffix("")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    extractor = extractor or CLIPFeatures()
    n_chunks = (len(paths) + chunk - 1) // chunk
    for c in range(n_chunks):
        f = chunk_dir / f"chunk_{c:05d}.npy"
        if f.exists():
            continue
        ims = []
        for p in paths[c * chunk : (c + 1) * chunk]:
            im = Image.open(p).convert("RGB")
            ims.append(transform(im) if transform else im)
        np.save(f, extractor(ims, batch_size=batch_size))
        LOG.info("features chunk %d/%d", c + 1, n_chunks)
    X = np.concatenate([np.load(chunk_dir / f"chunk_{c:05d}.npy") for c in range(n_chunks)])
    np.savez_compressed(out_npz, X=X, y=np.asarray(labels), paths=np.asarray(paths))
    return X


# ---------------------------------------------------------------- heads
class ProbeHead:
    """Linear (hidden=0) or 2-layer MLP head on frozen features; trained with AdamW + early stopping."""

    def __init__(self, dim: int, hidden: int = 0, dropout: float = 0.2):
        import torch.nn as nn

        self.dim, self.hidden = dim, hidden
        self.net = nn.Linear(dim, 1) if hidden == 0 else nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.temperature = 1.0

    def fit(self, X, y, Xv=None, yv=None, epochs: int = 50, lr: float = 1e-3, wd: float = 1e-4,
            batch_size: int = 256, patience: int = 5, seed: int = 42):
        import torch

        set_seed(seed)
        dev = get_device()
        self.net.to(dev)
        X = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd)
        lossf = torch.nn.BCEWithLogitsLoss()
        best, best_state, bad = float("inf"), None, 0
        g = torch.Generator().manual_seed(seed)
        for ep in range(epochs):
            self.net.train()
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), batch_size):
                b = perm[i : i + batch_size]
                opt.zero_grad()
                loss = lossf(self.net(X[b].to(dev)).squeeze(-1), y[b].to(dev))
                loss.backward()
                opt.step()
            if Xv is not None:
                vl = self._loss(Xv, yv)
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best_state:
            self.net.load_state_dict(best_state)
        return self

    def _logits(self, X):
        import torch

        self.net.eval()
        dev = next(self.net.parameters()).device
        with torch.no_grad():
            return self.net(torch.tensor(np.asarray(X), dtype=torch.float32, device=dev)).squeeze(-1).cpu().numpy()

    def _loss(self, X, y):
        z = self._logits(X)
        p = 1 / (1 + np.exp(-z))
        y = np.asarray(y)
        return float(-np.mean(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)))

    def calibrate(self, Xv, yv):
        from ..fusion.calibration import fit_temperature_binary

        self.temperature = fit_temperature_binary(self._logits(Xv), np.asarray(yv))
        return self.temperature

    def predict_proba(self, X) -> np.ndarray:
        return 1 / (1 + np.exp(-self._logits(X) / self.temperature))

    def save(self, p):
        import torch

        Path(p).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "dim": self.dim, "hidden": self.hidden, "T": self.temperature}, p)

    @classmethod
    def load(cls, p):
        import torch

        d = torch.load(p, map_location="cpu", weights_only=False)
        h = cls(d["dim"], d["hidden"])
        h.net.load_state_dict(d["state"])
        h.net.to(get_device())
        h.temperature = d.get("T", 1.0)
        return h


class AIImageDetector:
    """Inference wrapper: CLIP features -> trained head -> P(AI-generated)."""

    def __init__(self, head_path: str | Path, arch: str = "ViT-L-14", pretrained: str = "openai"):
        self.head = ProbeHead.load(head_path)
        self.feat = CLIPFeatures(arch, pretrained)

    def predict(self, image) -> float:
        from ..data.genimage import jpeg_debias  # same preprocessing as training (JPEG q96 re-encode)

        if not hasattr(image, "convert"):
            from PIL import Image

            image = Image.open(image)
        return float(self.head.predict_proba(self.feat([jpeg_debias(image.convert("RGB"))]))[0])


# ---------------------------------------------------------------- ResNet-50 baseline
def train_resnet50(train_items, val_items, out_dir, epochs: int = 5, batch_size: int = 64, lr: float = 1e-4,
                   img_size: int = 224, seed: int = 42, num_workers: int = 2):
    """train_items / val_items: list of (path, label). Saves best-val checkpoint + per-epoch ckpts (resumable)."""
    import torch
    import torchvision
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T
    from PIL import Image

    set_seed(seed)
    dev = get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # No resizing of the full image for train (crop) to keep generator artefacts; flips only.
    tr = T.Compose([T.RandomResizedCrop(img_size, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    te = T.Compose([T.Resize(256), T.CenterCrop(img_size), T.ToTensor(), norm])

    class DS(Dataset):
        def __init__(self, items, tf):
            self.items, self.tf = items, tf

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            p, y = self.items[i]
            return self.tf(Image.open(p).convert("RGB")), float(y)

    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Linear(m.fc.in_features, 1)
    m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    start, best = 0, -1.0
    last = out_dir / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=dev, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, best = st["epoch"] + 1, st["best"]
        LOG.info("resuming ResNet-50 from epoch %d", start)
    tl = DataLoader(DS(train_items, tr), batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    vl = DataLoader(DS(val_items, te), batch_size=batch_size, num_workers=num_workers)
    lossf = torch.nn.BCEWithLogitsLoss()
    for ep in range(start, epochs):
        m.train()
        for i, (x, y) in enumerate(tl):
            x, y = x.to(dev), y.float().to(dev)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = lossf(m(x).squeeze(-1).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if i % 100 == 0:
                LOG.info("resnet ep %d it %d loss %.4f", ep, i, loss.item())
        sched.step()
        probs, ys = predict_resnet(m, vl, dev)
        acc = float(((probs >= 0.5) == ys).mean())
        if acc > best:
            best = acc
            torch.save(m.state_dict(), out_dir / "best.pt")
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best}, last)
        LOG.info("resnet epoch %d val_acc %.4f", ep, acc)
    m.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev))
    return m


def predict_resnet(model, loader, dev=None):
    import torch

    dev = dev or get_device()
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = model(x.to(dev)).squeeze(-1).float()
            ps.append(torch.sigmoid(z).cpu().numpy()); ys.append(np.asarray(y))
    return np.concatenate(ps), np.concatenate(ys)
