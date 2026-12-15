"""Deepfake video datasets with VIDEO-level splits (never split frames of one video across sets).

Celeb-DF v2 (request form; research-only licence):
  <root>/Celeb-real/*.mp4, <root>/YouTube-real/*.mp4, <root>/Celeb-synthesis/*.mp4,
  <root>/List_of_testing_videos.txt  (official test list: "<label> <relpath>", label 1 = real)
  Same identities appear in real and fake videos, so we keep the official test list and
  carve validation out of the remaining videos grouped by identity (idX in file name).

SDFVD (fallback, used in our prototype): <root>/videos_real/*.mp4, <root>/videos_fake/*.mp4
  53 real + 53 fake. Real/fake files share index numbers (vs1 <-> vr1?) which may be the
  same source clip; we group by the numeric id so a source never spans train and test.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def _vids(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*") if p.suffix.lower() in VID_EXT)


def celebdf_splits(root: str | Path, val_frac: float = 0.1, seed: int = 42) -> dict[str, list[tuple[str, int]]]:
    """label 1 = FAKE (note: opposite to the official list, which uses 1 = real)."""
    root = Path(root)
    test = []
    test_set = set()
    lst = root / "List_of_testing_videos.txt"
    for line in lst.read_text().splitlines():
        if not line.strip():
            continue
        lab, rel = line.split(maxsplit=1)
        test.append((str(root / rel), 0 if lab == "1" else 1))
        test_set.add(rel)
    rest = []
    for sub, y in (("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)):
        for p in _vids(root / sub):
            if f"{sub}/{p.name}" not in test_set:
                rest.append((str(p), y))
    # group by target identity id (e.g. id0_id16_0003 -> id16 for fakes; id0_0003 -> id0 for reals)
    def ident(p):
        ids = re.findall(r"id(\d+)", Path(p).name)
        return ids[-1] if ids else Path(p).stem

    groups = sorted({ident(p) for p, _ in rest})
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_groups = set(groups[: max(1, int(len(groups) * val_frac))])
    train = [(p, y) for p, y in rest if ident(p) not in val_groups]
    val = [(p, y) for p, y in rest if ident(p) in val_groups]
    return {"train": train, "val": val, "test": test}


def sdfvd_splits(root: str | Path, test_frac: float = 0.2, val_frac: float = 0.1, seed: int = 42) -> dict:
    root = Path(root)
    real_dir = next((d for d in root.rglob("videos_real") if d.is_dir()), None)
    fake_dir = next((d for d in root.rglob("videos_fake") if d.is_dir()), None)
    if real_dir is None or fake_dir is None:
        raise FileNotFoundError(f"videos_real / videos_fake not found under {root}")
    items = [(str(p), 0) for p in _vids(real_dir)] + [(str(p), 1) for p in _vids(fake_dir)]

    def gid(p):
        m = re.search(r"(\d+)", Path(p).stem)
        return m.group(1) if m else Path(p).stem

    groups = sorted({gid(p) for p, _ in items}, key=lambda s: (len(s), s))
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, int(len(groups) * test_frac))
    n_val = max(1, int(len(groups) * val_frac))
    test_g, val_g = set(groups[:n_test]), set(groups[n_test : n_test + n_val])
    return {
        "train": [(p, y) for p, y in items if gid(p) not in test_g | val_g],
        "val": [(p, y) for p, y in items if gid(p) in val_g],
        "test": [(p, y) for p, y in items if gid(p) in test_g],
    }
