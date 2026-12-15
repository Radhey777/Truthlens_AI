"""GenImage (Zhu et al., NeurIPS 2023; CC BY-NC-SA 4.0) subset sampling.

Expected layout per generator after unzip (official + Kaggle mirror):
  <root>/<generator>/{train,val}/{ai,nature}/*.{png,JPEG}

KNOWN SHORTCUT: in GenImage the real ("nature") images are ImageNet JPEGs while generated
images are PNGs (and SD images are 512x512). A detector can learn "JPEG vs PNG" instead of
"real vs generated" (Grommelt et al., 2024, "Fake or JPEG?"). We therefore (a) re-encode
every image to JPEG q=96 at load time by default (`debias_jpeg=True`) and (b) always report
the JPEG/resize robustness table. Report this in the paper.
"""
from __future__ import annotations

import random
from pathlib import Path

from ..utils import path

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)


def find_split_dirs(gen_root: Path, split: str) -> tuple[Path, Path]:
    """Locate {split}/ai and {split}/nature, tolerating an extra nesting level from zips."""
    for cand in [gen_root, *[p for p in gen_root.glob("*") if p.is_dir()], *[p for p in gen_root.glob("*/*") if p.is_dir()]]:
        ai, nat = cand / split / "ai", cand / split / "nature"
        if ai.is_dir() and nat.is_dir():
            return ai, nat
    raise FileNotFoundError(f"{split}/ai and {split}/nature not found under {gen_root}")


def sample_balanced(generator: str, split: str, n_per_class: int, seed: int = 42, root: str | Path | None = None) -> list[tuple[str, int]]:
    """Return [(path, label)] with label 1 = AI-generated, 0 = real; balanced, shuffled, deterministic."""
    root = Path(root) if root else path("raw", "genimage")
    ai, nat = find_split_dirs(root / generator, split)
    rng = random.Random(seed)
    a, n = list_images(ai), list_images(nat)
    rng.shuffle(a)
    rng.shuffle(n)
    k = min(n_per_class, len(a), len(n))
    items = [(str(p), 1) for p in a[:k]] + [(str(p), 0) for p in n[:k]]
    rng.shuffle(items)
    return items


def jpeg_debias(im, quality: int = 96):
    from ..image.robustness import jpeg

    return jpeg(im, quality)
