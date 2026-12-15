"""Shared utilities: seeding, config loading, paths, JSON I/O, logging."""
from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import yaml

LOG = logging.getLogger("truthlens")
if not LOG.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    LOG.addHandler(h)
    LOG.setLevel(os.environ.get("TRUTHLENS_LOGLEVEL", "INFO"))
    LOG.propagate = False

REPO_ROOT = Path(__file__).resolve().parents[1]
# Where metrics/figures/run logs go. Smoke tests point this elsewhere so they never mix with real results.
RESULTS = Path(os.environ.get("TRUTHLENS_RESULTS", REPO_ROOT / "results"))


def data_root() -> Path:
    """Root for raw/processed data and checkpoints.

    On Colab set TRUTHLENS_DATA=/content/drive/MyDrive/truthlens so everything is
    persisted on Google Drive and runs are resumable.
    """
    return Path(os.environ.get("TRUTHLENS_DATA", REPO_ROOT / "workdir")).expanduser()


def path(*parts: str, mkdir: bool = False) -> Path:
    p = data_root().joinpath(*parts)
    if mkdir:
        p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_config(cfg_path: str | Path, overrides: dict | None = None) -> dict:
    """Load a YAML config; supports `base:` inheritance (relative path)."""
    cfg_path = Path(cfg_path)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = REPO_ROOT / cfg_path
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        merged = load_config(cfg_path.parent / base)
        cfg = deep_update(merged, cfg)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def save_json(obj: Any, p: str | Path) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def load_json(p: str | Path) -> Any:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def get_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class RunLogger:
    """Append-only JSONL run log: every experiment writes config + metrics + env info."""

    def __init__(self, name: str, cfg: dict | None = None, out_dir: str | Path | None = None):
        self.name = name
        self.out_dir = Path(out_dir or RESULTS / "runs")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.start = time.time()
        self.record = {
            "run": name,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": cfg or {},
            "env": _env_info(),
        }

    def finish(self, metrics: dict) -> dict:
        self.record["metrics"] = metrics
        self.record["seconds"] = round(time.time() - self.start, 1)
        with open(self.out_dir / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(self.record, ensure_ascii=False, default=str) + "\n")
        return self.record


def _env_info() -> dict:
    info = {"device": get_device()}
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    import platform

    info["python"] = platform.python_version()
    info["host"] = "colab" if "COLAB_RELEASE_TAG" in os.environ else platform.node()
    return info


def get_secret(name: str) -> str | None:
    """Read a secret from env vars or Colab Secrets. Never hard-code keys."""
    v = os.environ.get(name)
    if v:
        return v
    try:  # pragma: no cover - only on Colab
        from google.colab import userdata

        return userdata.get(name)
    except Exception:
        return None


def keep_in_ram(model):
    """Copy embedding tables into RAM. Weights loaded from safetensors can stay memory-mapped, and then every
    new token's first lookup is a disk read (several seconds per query on a laptop)."""
    try:
        import torch

        for m in model.modules():
            if isinstance(m, torch.nn.Embedding):
                m.weight.data = m.weight.data.clone()
    except Exception as e:  # pragma: no cover - best effort speed-up
        LOG.debug("keep_in_ram skipped: %s", e)
    return model
