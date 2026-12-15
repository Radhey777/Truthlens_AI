"""Temperature scaling (Guo et al., ICML 2017) for binary and multi-class logits."""
from __future__ import annotations

import numpy as np


def _nll_multi(logits, y, T):
    z = logits / T
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -logp[np.arange(len(y)), y].mean()


def fit_temperature(logits: np.ndarray, y: np.ndarray, grid=None) -> float:
    """Fit T on held-out data by minimising NLL (1-D search: robust, no autograd needed)."""
    logits, y = np.asarray(logits, float), np.asarray(y, int)
    grid = grid if grid is not None else np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    losses = [_nll_multi(logits, y, T) for T in grid]
    return float(grid[int(np.argmin(losses))])


def fit_temperature_binary(logit: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(logit, float).reshape(-1, 1)
    return fit_temperature(np.concatenate([np.zeros_like(z), z], 1), np.asarray(y, int))


def softmax(z, T: float = 1.0):
    z = np.asarray(z, float) / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def entropy(p) -> float:
    p = np.clip(np.asarray(p, float), 1e-9, 1)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))  # normalised to [0,1]
