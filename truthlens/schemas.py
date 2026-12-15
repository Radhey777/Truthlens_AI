"""Typed data structures passed between modules."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class ClaimContext:
    claim: str
    claimed_date: Optional[str] = None
    claimed_location: Optional[str] = None
    claimed_event: Optional[str] = None
    entities: list[str] = field(default_factory=list)
    language: str = "en"
    extractor: str = "rules"  # "llm" or "rules"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvidenceItem:
    text: str
    source: str = ""  # publisher / site
    url: str = ""
    date: Optional[str] = None  # ISO date if known
    score: float = 0.0
    origin: str = "kb"  # kb | factcheck_api | web | image_caption
    rating: Optional[str] = None  # textual rating from ClaimReview, if any
    doc_id: Optional[str] = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModuleScores:
    """All scalar signals feeding the fusion layer. None = module not run."""

    ai_generated_prob: Optional[float] = None
    manipulation_prob: Optional[float] = None  # video deepfake probability
    support_prob: Optional[float] = None
    refute_prob: Optional[float] = None
    nei_prob: Optional[float] = None
    date_mismatch: Optional[float] = None
    location_mismatch: Optional[float] = None
    event_mismatch: Optional[float] = None
    source_reliability: Optional[float] = None
    n_evidence: int = 0
    evidence_quality: Optional[float] = None  # mean retrieval score of top evidence
    factcheck_refute: Optional[float] = None  # from ClaimReview textual ratings
    uncertainty: dict = field(default_factory=dict)  # per-module predictive entropy
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VerifyResult:
    verdict: str
    confidence: float
    explanation: str
    evidence: list[EvidenceItem]
    scores: ModuleScores
    context: Optional[ClaimContext] = None
    original_context: dict = field(default_factory=dict)
    cited_evidence: list[int] = field(default_factory=list)
    fusion: str = "rules"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d
