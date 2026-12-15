"""Transparent rule-based fusion (baseline). Every rule is human-readable and logged."""
from __future__ import annotations

from ..schemas import ModuleScores

DEFAULT_T = {
    "ai_gen": 0.7,          # P(AI-generated) above this -> Contradicted
    "manip": 0.7,           # P(deepfake) above this -> Contradicted
    "context": 0.6,         # max(date, location, event) mismatch above this -> Misleading
    "refute": 0.55,         # verifier P(REFUTES)
    "support": 0.55,        # verifier P(SUPPORTS)
    "fc_refute": 0.9,       # ClaimReview rating says false
    "min_evidence": 1,
    "abstain": 0.5,         # confidence below this -> Insufficient Evidence
    "margin": 0.0,          # support and refute must differ by at least this much (demo: 0.2)
}


def rule_fusion(s: ModuleScores, t: dict | None = None) -> tuple[str, float, list[str]]:
    t = {**DEFAULT_T, **(t or {})}
    why = []
    # 1) forensic evidence: synthetic or manipulated media contradicts any claim that it is real
    if s.ai_generated_prob is not None and s.ai_generated_prob >= t["ai_gen"]:
        why.append(f"AI-generation probability {s.ai_generated_prob:.2f} >= {t['ai_gen']}")
        return "Contradicted", float(s.ai_generated_prob), why
    if s.manipulation_prob is not None and s.manipulation_prob >= t["manip"]:
        why.append(f"deepfake probability {s.manipulation_prob:.2f} >= {t['manip']}")
        return "Contradicted", float(s.manipulation_prob), why
    # 2) authentic media but wrong context -> Misleading
    ctx = [v for v in (s.date_mismatch, s.location_mismatch, s.event_mismatch) if v is not None]
    if ctx and max(ctx) >= t["context"]:
        auth = 1 - max(x for x in (s.ai_generated_prob, s.manipulation_prob, 0.0) if x is not None)
        conf = max(ctx) * (0.5 + 0.5 * auth)
        why.append(f"context mismatch {max(ctx):.2f} (date={s.date_mismatch}, loc={s.location_mismatch}, event={s.event_mismatch})")
        if conf >= t["abstain"]:
            return "Misleading", float(conf), why
    # 3) no evidence -> abstain
    if s.n_evidence < t["min_evidence"]:
        why.append("no retrievable evidence")
        return "Insufficient Evidence", 1.0 - (s.evidence_quality or 0.0), why
    # 4) fact-check rating explicitly false
    if s.extra.get("factcheck_true"):
        why.append("a matching fact-check rates this claim true")
        return "Supported", 0.85 * (s.source_reliability or 0.9), why
    if s.factcheck_refute is not None and s.factcheck_refute >= 0.7 and s.extra.get("factcheck_ooc"):
        why.append("matching fact-check rates the media as real but out of context / misleading")
        return "Misleading", 0.85 * (s.source_reliability or 0.9), why
    if s.factcheck_refute is not None and s.factcheck_refute >= t["fc_refute"]:
        why.append("matching fact-check rates the claim false")
        return "Contradicted", 0.9 * (s.source_reliability or 0.9), why
    # 5) text verifier
    sp, rp = s.support_prob or 0.0, s.refute_prob or 0.0
    if s.refute_prob is not None and s.refute_prob >= t["refute"] and rp - sp >= t["margin"]:
        why.append(f"verifier P(REFUTES)={s.refute_prob:.2f}")
        return "Contradicted", float(s.refute_prob), why
    if s.support_prob is not None and s.support_prob >= t["support"] and sp - rp >= t["margin"]:
        rel = s.source_reliability if s.source_reliability is not None else 0.5
        conf = float(s.support_prob) * (0.6 + 0.4 * rel)
        why.append(f"verifier P(SUPPORTS)={s.support_prob:.2f}, source reliability {rel:.2f}")
        if conf >= t["abstain"]:
            return "Supported", conf, why
    why.append("no signal passed its threshold")
    return "Insufficient Evidence", 0.5, why
