"""Data models for 1:1 verification and 1:N identification results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from src.classical.matching_models import MatchResult

AggregationStrategy = Literal["max", "mean", "top_2_mean"]
IdentificationMode = Literal["closed_set", "open_set"]

UNKNOWN_IDENTITY = "Unknown"


@dataclass(frozen=True)
class VerificationResult:
    """Result of a 1:1 fingerprint verification decision.

    Note:
        ``similarity_score`` is an uncalibrated similarity score in ``[0, 1]``,
        NOT a probability.
    """

    probe_id: str
    claimed_identity: str
    similarity_score: float
    threshold: float
    accepted: bool
    aggregation: AggregationStrategy
    num_enrolled_templates: int
    best_match: MatchResult | None
    template_scores: tuple[dict[str, Any], ...]
    elapsed_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "claimed_identity": self.claimed_identity,
            "similarity_score": round(float(self.similarity_score), 6),
            "threshold": round(float(self.threshold), 6),
            "accepted": bool(self.accepted),
            "aggregation": self.aggregation,
            "num_enrolled_templates": int(self.num_enrolled_templates),
            "best_matched_minutiae": int(self.best_match.num_matched) if self.best_match else 0,
            "best_gallery_id": self.best_match.gallery_id if self.best_match else None,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class IdentityCandidate:
    """Ranked candidate identity returned during 1:N identification."""

    rank: int
    identity_id: str
    similarity_score: float
    matched_minutiae: int
    best_gallery_id: str
    num_templates: int
    best_match: MatchResult | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "identity_id": self.identity_id,
            "similarity_score": round(float(self.similarity_score), 6),
            "matched_minutiae": int(self.matched_minutiae),
            "best_gallery_id": self.best_gallery_id,
            "num_templates": int(self.num_templates),
        }


@dataclass(frozen=True)
class IdentificationResult:
    """Result of a 1:N fingerprint identification search (closed-set or open-set)."""

    probe_id: str
    mode: IdentificationMode
    predicted_identity: str
    is_unknown: bool
    best_score: float
    threshold: float | None
    aggregation: AggregationStrategy
    candidates: tuple[IdentityCandidate, ...]
    gallery_identities: int
    gallery_templates: int
    elapsed_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "mode": self.mode,
            "predicted_identity": self.predicted_identity,
            "is_unknown": bool(self.is_unknown),
            "best_score": round(float(self.best_score), 6),
            "threshold": None if self.threshold is None else round(float(self.threshold), 6),
            "aggregation": self.aggregation,
            "gallery_identities": int(self.gallery_identities),
            "gallery_templates": int(self.gallery_templates),
            "candidates": [c.to_summary_dict() for c in self.candidates],
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "metadata": self.metadata,
        }
