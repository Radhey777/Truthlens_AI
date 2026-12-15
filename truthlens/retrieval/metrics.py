"""Retrieval metrics: Recall@k (any-hit and fraction-of-gold), MRR, nDCG@k."""
from __future__ import annotations

import math

import numpy as np


def retrieval_metrics(ranked: list[list[str]], gold: list[set[str]], ks=(1, 5, 10, 20, 50, 100)) -> dict:
    assert len(ranked) == len(gold)
    out = {}
    valid = [(r, g) for r, g in zip(ranked, gold) if g]
    n = len(valid)
    for k in ks:
        hit = np.mean([any(d in g for d in r[:k]) for r, g in valid])
        frac = np.mean([len(set(r[:k]) & g) / len(g) for r, g in valid])
        out[f"hit@{k}"] = float(hit)
        out[f"recall@{k}"] = float(frac)
    rr = []
    ndcg10 = []
    for r, g in valid:
        rank = next((i + 1 for i, d in enumerate(r) if d in g), None)
        rr.append(1.0 / rank if rank else 0.0)
        dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(r[:10]) if d in g)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(g))))
        ndcg10.append(dcg / idcg)
    out["mrr"] = float(np.mean(rr))
    out["ndcg@10"] = float(np.mean(ndcg10))
    out["n_queries"] = n
    return out
