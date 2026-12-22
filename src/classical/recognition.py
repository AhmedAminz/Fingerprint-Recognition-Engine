"""Verification (1:1) and Identification (1:N) engines for classical matching.

Uses only predefined FVC2004 B galleries grouped by database-scoped
``identity_id`` (``<database_name>/<finger_id>``). Manual enrollment or identity
registration is intentionally not supported.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from src.classical.matching import match_templates
from src.classical.matching_models import MatcherConfig, MatchResult
from src.classical.models import FingerprintTemplate
from src.classical.recognition_models import (
    UNKNOWN_IDENTITY,
    AggregationStrategy,
    IdentificationMode,
    IdentificationResult,
    IdentityCandidate,
    VerificationResult,
)


def aggregate_template_scores(
    scores: Sequence[float],
    strategy: AggregationStrategy = "max",
) -> float:
    """Aggregate similarity scores across multiple enrolled templates of one identity.

    Args:
        scores: Per-template similarity scores in ``[0, 1]``.
        strategy: One of ``"max"`` (standard FVC multi-impression rule),
            ``"mean"``, or ``"top_2_mean"``.
    """
    if not scores:
        raise ValueError("Cannot aggregate an empty sequence of scores.")
    arr = np.asarray(scores, dtype=np.float64)
    if strategy == "max":
        return float(np.max(arr))
    if strategy == "mean":
        return float(np.mean(arr))
    if strategy == "top_2_mean":
        top = np.sort(arr)[-min(2, len(arr)) :]
        return float(np.mean(top))
    raise ValueError(
        f"Unsupported aggregation strategy {strategy!r}. Expected 'max', 'mean', or 'top_2_mean'."
    )


def group_gallery_by_identity(
    templates: Sequence[FingerprintTemplate],
) -> dict[str, list[FingerprintTemplate]]:
    """Group templates strictly by database-scoped ``identity_id``."""
    if not templates:
        raise ValueError("Gallery templates cannot be empty.")
    databases = {t.database_name for t in templates}
    if len(databases) > 1:
        raise ValueError(
            f"Gallery mixes multiple databases ({sorted(databases)}). "
            "Maintain independent galleries per FVC2004 B database."
        )
    grouped: dict[str, list[FingerprintTemplate]] = defaultdict(list)
    for tpl in templates:
        grouped[tpl.identity_id].append(tpl)
    return {k: sorted(v, key=lambda t: t.template_id) for k, v in sorted(grouped.items())}


def verify_identity(
    probe: FingerprintTemplate,
    claimed_identity: str,
    gallery_templates: Sequence[FingerprintTemplate],
    threshold: float,
    matcher_config: MatcherConfig | None = None,
    matcher_method: str = "hough_alignment",
    aggregation: AggregationStrategy = "max",
) -> VerificationResult:
    """Perform 1:1 verification of ``probe`` against enrolled templates of ``claimed_identity``."""
    t0 = time.perf_counter()
    grouped = group_gallery_by_identity(gallery_templates)

    gallery_db = next(iter(gallery_templates)).database_name
    if probe.database_name != gallery_db:
        raise ValueError(
            f"Database namespace mismatch: probe={probe.database_name!r}, gallery={gallery_db!r}."
        )
    if claimed_identity not in grouped:
        raise KeyError(
            f"Claimed identity {claimed_identity!r} not found in gallery {gallery_db!r}. "
            f"Available identities: {list(grouped.keys())}"
        )

    enrolled = grouped[claimed_identity]
    matches: list[MatchResult] = []
    template_scores: list[dict] = []
    for g_tpl in enrolled:
        mr = match_templates(probe, g_tpl, config=matcher_config, method=matcher_method)
        matches.append(mr)
        template_scores.append(
            {
                "gallery_id": g_tpl.template_id,
                "similarity_score": round(float(mr.similarity_score), 6),
                "num_matched": int(mr.num_matched),
                "elapsed_ms": round(float(mr.elapsed_ms), 3),
            }
        )

    agg_score = aggregate_template_scores(
        [m.similarity_score for m in matches],
        strategy=aggregation,
    )
    best_match = max(matches, key=lambda m: (m.similarity_score, m.num_matched, m.gallery_id))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return VerificationResult(
        probe_id=probe.template_id,
        claimed_identity=claimed_identity,
        similarity_score=agg_score,
        threshold=float(threshold),
        accepted=bool(agg_score >= threshold),
        aggregation=aggregation,
        num_enrolled_templates=len(enrolled),
        best_match=best_match,
        template_scores=tuple(template_scores),
        elapsed_ms=elapsed_ms,
        metadata={
            "matcher_method": matcher_method,
            "database_name": gallery_db,
            "score_note": "Uncalibrated similarity score, not a probability.",
        },
    )


def identify_probe(
    probe: FingerprintTemplate,
    gallery_templates: Sequence[FingerprintTemplate],
    mode: IdentificationMode = "open_set",
    threshold: float | None = None,
    matcher_config: MatcherConfig | None = None,
    matcher_method: str = "hough_alignment",
    aggregation: AggregationStrategy = "max",
    top_k: int | None = None,
) -> IdentificationResult:
    """Perform 1:N identification search over a predefined single-database gallery.

    In ``"open_set"`` mode, ``threshold`` is required and probes whose best
    aggregated score falls below ``threshold`` are rejected as ``"Unknown"``.
    In ``"closed_set"`` mode, the highest-scoring gallery identity is always returned.
    """
    if mode not in {"closed_set", "open_set"}:
        raise ValueError(f"Unsupported mode {mode!r}. Expected 'closed_set' or 'open_set'.")
    if mode == "open_set" and threshold is None:
        raise ValueError("threshold must be provided in 'open_set' identification mode.")

    t0 = time.perf_counter()
    grouped = group_gallery_by_identity(gallery_templates)
    gallery_db = next(iter(gallery_templates)).database_name
    if probe.database_name != gallery_db:
        raise ValueError(
            f"Database namespace mismatch: probe={probe.database_name!r}, gallery={gallery_db!r}."
        )

    raw_candidates: list[tuple[str, float, int, MatchResult, int]] = []
    for identity_id, enrolled in grouped.items():
        matches = [
            match_templates(probe, g_tpl, config=matcher_config, method=matcher_method)
            for g_tpl in enrolled
        ]
        agg_score = aggregate_template_scores(
            [m.similarity_score for m in matches],
            strategy=aggregation,
        )
        best_match = max(matches, key=lambda m: (m.similarity_score, m.num_matched, m.gallery_id))
        raw_candidates.append(
            (identity_id, agg_score, best_match.num_matched, best_match, len(enrolled))
        )

    # Sort descending by score, then matched count; break ties deterministically by identity_id.
    raw_candidates.sort(key=lambda item: (-item[1], -item[2], item[0]))

    ranked = tuple(
        IdentityCandidate(
            rank=idx + 1,
            identity_id=identity_id,
            similarity_score=score,
            matched_minutiae=matched_cnt,
            best_gallery_id=best_match.gallery_id,
            num_templates=num_tpls,
            best_match=best_match,
        )
        for idx, (identity_id, score, matched_cnt, best_match, num_tpls) in enumerate(raw_candidates)
    )

    best_candidate = ranked[0]
    if mode == "open_set" and best_candidate.similarity_score < float(threshold):  # type: ignore[arg-type]
        predicted = UNKNOWN_IDENTITY
        is_unknown = True
    else:
        predicted = best_candidate.identity_id
        is_unknown = False

    returned_candidates = ranked[:top_k] if (top_k is not None and top_k > 0) else ranked
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return IdentificationResult(
        probe_id=probe.template_id,
        mode=mode,
        predicted_identity=predicted,
        is_unknown=is_unknown,
        best_score=best_candidate.similarity_score,
        threshold=None if threshold is None else float(threshold),
        aggregation=aggregation,
        candidates=returned_candidates,
        gallery_identities=len(grouped),
        gallery_templates=len(gallery_templates),
        elapsed_ms=elapsed_ms,
        metadata={
            "matcher_method": matcher_method,
            "database_name": gallery_db,
            "score_note": "Uncalibrated similarity score, not a probability.",
        },
    )
