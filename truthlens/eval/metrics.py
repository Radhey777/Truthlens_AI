"""Classification metrics + 300-dpi figures (confusion matrix, ROC, reliability diagram)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def classification_metrics(y_true, y_pred, probs=None, labels: list[str] | None = None) -> dict:
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                                 roc_auc_score)

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n_cls = len(labels) if labels else int(max(y_true.max(), y_pred.max()) + 1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(n_cls)), zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(n_cls)), zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=list(range(n_cls)), zero_division=0)),
        "per_class": {
            (labels[i] if labels else str(i)): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in range(n_cls)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(n_cls))).tolist(),
    }
    if n_cls == 2:
        out["precision"] = float(p[1])
        out["recall"] = float(r[1])
        out["f1"] = float(f[1])
    if probs is not None:
        probs = np.asarray(probs)
        try:
            if n_cls == 2:
                pos = probs[:, 1] if probs.ndim == 2 else probs
                out["auc"] = float(roc_auc_score(y_true, pos))
            elif len(np.unique(y_true)) == n_cls:
                out["auc_ovr_macro"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        except ValueError:
            pass
    return out


def binary_metrics(y_true, p_pos, threshold: float = 0.5) -> dict:
    p_pos = np.asarray(p_pos, dtype=float)
    return classification_metrics(y_true, (p_pos >= threshold).astype(int), np.stack([1 - p_pos, p_pos], 1), labels=["real", "fake"])


def expected_calibration_error(conf, correct, n_bins: int = 15) -> float:
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    return plt


def plot_confusion(cm, labels, out: str | Path, title: str = "", normalize: bool = True):
    plt = _plt()
    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(labels), 1.0 + 0.8 * len(labels)))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{int(cm[i, j])}\n({shown[i, j]:.2f})" if normalize else int(cm[i, j]),
                    ha="center", va="center", fontsize=7, color="white" if shown[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if title:
        ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_roc(curves: dict[str, tuple], out: str | Path, title: str = "ROC"):
    """curves: name -> (y_true, score)."""
    from sklearn.metrics import roc_auc_score, roc_curve

    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=1.5, label=f"{name} (AUC={roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_reliability(series: dict[str, tuple], out: str | Path, n_bins: int = 10, title: str = "Reliability diagram"):
    """series: name -> (confidence, correct)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    bins = np.linspace(0, 1, n_bins + 1)
    for name, (conf, corr) in series.items():
        conf, corr = np.asarray(conf), np.asarray(corr, float)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 0:
                xs.append(conf[m].mean())
                ys.append(corr[m].mean())
        ax.plot(xs, ys, "o-", ms=3, label=f"{name} (ECE={expected_calibration_error(conf, corr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
