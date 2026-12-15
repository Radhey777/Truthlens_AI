"""Fusion feature vector. Missing signals are imputed with neutral values AND flagged with
an indicator, so the learned fusion can tell "not run" from "run and said 0"."""
from __future__ import annotations

import numpy as np

from ..schemas import ModuleScores

SIGNALS = [
    ("ai_generated_prob", 0.5),
    ("manipulation_prob", 0.5),
    ("support_prob", 1 / 3),
    ("refute_prob", 1 / 3),
    ("nei_prob", 1 / 3),
    ("date_mismatch", 0.5),
    ("location_mismatch", 0.5),
    ("event_mismatch", 0.5),
    ("source_reliability", 0.5),
    ("evidence_quality", 0.0),
    ("factcheck_refute", 0.5),
]
FEATURE_NAMES = [n for n, _ in SIGNALS] + [f"has_{n}" for n, _ in SIGNALS] + ["log_n_evidence", "text_uncertainty", "media_uncertainty"]


def to_vector(s: ModuleScores) -> np.ndarray:
    vals, mask = [], []
    for name, neutral in SIGNALS:
        v = getattr(s, name)
        vals.append(neutral if v is None else float(v))
        mask.append(0.0 if v is None else 1.0)
    u = s.uncertainty or {}
    extra = [np.log1p(s.n_evidence), float(u.get("text", 1.0)), float(u.get("media", 1.0))]
    return np.asarray(vals + mask + extra, dtype="float32")


def drop_groups(s: ModuleScores, groups: set[str]) -> ModuleScores:
    """Ablation helper: blank out whole module groups (rag | forensic | text)."""
    import copy

    s = copy.deepcopy(s)
    if "forensic" in groups:
        s.ai_generated_prob = s.manipulation_prob = None
        s.uncertainty.pop("media", None)
    if "rag" in groups:
        s.date_mismatch = s.location_mismatch = s.event_mismatch = None
        s.source_reliability = s.evidence_quality = s.factcheck_refute = None
        s.n_evidence = 0
    if "text" in groups:
        s.support_prob = s.refute_prob = s.nei_prob = None
        s.uncertainty.pop("text", None)
    return s
