"""Engine-agnostic biometric verification evaluation metrics.

Supports threshold sweeping, numerical linear-interpolation EER, ROC-AUC,
TAR@FAR operating points, score distribution summaries, and leakage-free
validation-to-test threshold calibration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class DistributionSummary:
    """Descriptive statistics for a 1-D score distribution."""

    count: int
    mean: float
    std: float
    median: float
    min_val: float
    max_val: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": int(self.count),
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "median": round(self.median, 6),
            "min": round(self.min_val, 6),
            "max": round(self.max_val, 6),
        }


@dataclass(frozen=True)
class VerificationMetrics:
    """Complete verification metrics computed from genuine and impostor scores."""

    eer: float
    eer_threshold: float
    roc_auc: float
    tar_at_far: dict[str, float]
    thresholds: np.ndarray
    far: np.ndarray
    frr: np.ndarray
    genuine_summary: DistributionSummary
    impostor_summary: DistributionSummary
    mean_time_ms: float | None = None
    calibrated_threshold: float | None = None
    far_at_calibrated: float | None = None
    frr_at_calibrated: float | None = None
    tar_at_calibrated: float | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and summaries (omitting raw curve arrays)."""
        data: dict[str, Any] = {
            "eer": round(float(self.eer), 6),
            "eer_pct": round(float(self.eer) * 100.0, 2),
            "eer_threshold": round(float(self.eer_threshold), 6),
            "roc_auc": round(float(self.roc_auc), 6),
            "tar_at_far": {k: round(float(v), 6) for k, v in self.tar_at_far.items()},
            "genuine_summary": self.genuine_summary.to_dict(),
            "impostor_summary": self.impostor_summary.to_dict(),
            "mean_time_ms": None if self.mean_time_ms is None else round(float(self.mean_time_ms), 4),
        }
        if self.calibrated_threshold is not None:
            data["calibrated_operating_point"] = {
                "threshold": round(float(self.calibrated_threshold), 6),
                "far": round(float(self.far_at_calibrated or 0.0), 6),
                "frr": round(float(self.frr_at_calibrated or 0.0), 6),
                "tar": round(float(self.tar_at_calibrated or 0.0), 6),
            }
        return data

    def curves_dict(self) -> dict[str, np.ndarray]:
        """Return threshold/FAR/FRR arrays for NPZ persistence or plotting."""
        return {
            "thresholds": self.thresholds,
            "far": self.far,
            "frr": self.frr,
        }


def summarize_scores(scores: np.ndarray) -> DistributionSummary:
    """Compute summary statistics for a non-empty 1-D score array."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Score array must not be empty.")
    return DistributionSummary(
        count=int(arr.size),
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        median=float(np.median(arr)),
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
    )


def sweep_far_frr(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    num_thresholds: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep thresholds and compute ``(thresholds, far, frr)`` arrays.

    Acceptance rule: ``score >= threshold``.
    - ``FAR(t) = mean(impostor_scores >= t)`` (non-increasing in ``t``)
    - ``FRR(t) = mean(genuine_scores < t)`` (non-decreasing in ``t``)
    """
    gen = np.asarray(genuine_scores, dtype=np.float64)
    imp = np.asarray(impostor_scores, dtype=np.float64)
    if gen.size == 0 or imp.size == 0:
        raise ValueError("Both genuine_scores and impostor_scores must be non-empty.")

    combined = np.concatenate([gen, imp])
    lo = float(np.min(combined)) - 1e-6
    hi = float(np.max(combined)) + 1e-6
    grid = np.linspace(lo, hi, num_thresholds, dtype=np.float64)
    # Include exact unique score boundaries to preserve step fidelity.
    unique_scores = np.unique(combined)
    if len(unique_scores) <= 2000:
        thresholds = np.unique(np.concatenate([grid, unique_scores]))
    else:
        thresholds = grid

    # Vectorized via sorting + searchsorted (O((N+M) log N)).
    gen_sorted = np.sort(gen)
    imp_sorted = np.sort(imp)
    frr = np.searchsorted(gen_sorted, thresholds, side="left") / float(gen.size)
    imp_below = np.searchsorted(imp_sorted, thresholds, side="left")
    far = (imp.size - imp_below) / float(imp.size)
    return thresholds, far, frr


def compute_eer(
    thresholds: np.ndarray,
    far: np.ndarray,
    frr: np.ndarray,
) -> tuple[float, float]:
    """Compute Equal Error Rate and threshold via linear interpolation.

    Finds the crossing where ``d(t) = FAR(t) - FRR(t)`` transitions from ``>= 0``
    to ``<= 0`` and linearly interpolates both ``EER`` and ``eer_threshold``.
    """
    diff = far - frr
    # Exact zero crossing check.
    exact = np.where(np.isclose(diff, 0.0, atol=1e-12))[0]
    if exact.size > 0:
        idx = int(exact[len(exact) // 2])
        return float(0.5 * (far[idx] + frr[idx])), float(thresholds[idx])

    # Sign change between idx and idx+1 (diff goes positive -> negative).
    crossings = np.where((diff[:-1] > 0.0) & (diff[1:] < 0.0))[0]
    if crossings.size == 0:
        idx = int(np.argmin(np.abs(diff)))
        return float(0.5 * (far[idx] + frr[idx])), float(thresholds[idx])

    i = int(crossings[0])
    d0 = float(diff[i])
    d1 = float(diff[i + 1])
    alpha = d0 / (d0 - d1)
    eer_thresh = float(thresholds[i] + alpha * (thresholds[i + 1] - thresholds[i]))
    far_cross = float(far[i] + alpha * (far[i + 1] - far[i]))
    frr_cross = float(frr[i] + alpha * (frr[i + 1] - frr[i]))
    return float(0.5 * (far_cross + frr_cross)), eer_thresh


def compute_tar_at_far(
    far: np.ndarray,
    frr: np.ndarray,
    far_targets: Sequence[float] = (0.01, 0.05, 0.10),
) -> dict[str, float]:
    """Compute True Acceptance Rate (``1 - FRR``) at target FAR operating points.

    Uses conservative selection: maximum ``TAR`` among all thresholds satisfying
    ``FAR(t) <= target_far`` (returns ``0.0`` if no threshold achieves ``<= target_far``).
    """
    tar = 1.0 - frr
    out: dict[str, float] = {}
    for target in far_targets:
        mask = far <= target + 1e-12
        val = float(np.max(tar[mask])) if np.any(mask) else 0.0
        key = f"tar_at_far_{target:.3f}".rstrip("0").rstrip(".")
        out[key] = val
    return out


def calibrate_eer_threshold(
    val_genuine_scores: np.ndarray,
    val_impostor_scores: np.ndarray,
    num_thresholds: int = 500,
) -> float:
    """Derive a decision threshold strictly from validation scores (EER operating point)."""
    thresholds, far, frr = sweep_far_frr(
        val_genuine_scores, val_impostor_scores, num_thresholds=num_thresholds
    )
    _, eer_threshold = compute_eer(thresholds, far, frr)
    return eer_threshold


def evaluate_verification(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    calibrated_threshold: float | None = None,
    far_targets: Sequence[float] = (0.01, 0.05, 0.10),
    num_thresholds: int = 500,
    mean_time_ms: float | None = None,
) -> VerificationMetrics:
    """Evaluate 1:1 verification metrics from genuine and impostor similarity scores."""
    gen = np.asarray(genuine_scores, dtype=np.float64)
    imp = np.asarray(impostor_scores, dtype=np.float64)
    thresholds, far, frr = sweep_far_frr(gen, imp, num_thresholds=num_thresholds)
    eer, eer_threshold = compute_eer(thresholds, far, frr)
    tar_at_far = compute_tar_at_far(far, frr, far_targets=far_targets)

    y_true = np.concatenate([np.ones(gen.size, dtype=np.int32), np.zeros(imp.size, dtype=np.int32)])
    y_score = np.concatenate([gen, imp])
    auc = float(roc_auc_score(y_true, y_score))

    far_cal: float | None = None
    frr_cal: float | None = None
    tar_cal: float | None = None
    if calibrated_threshold is not None:
        t = float(calibrated_threshold)
        far_cal = float(np.mean(imp >= t))
        frr_cal = float(np.mean(gen < t))
        tar_cal = 1.0 - frr_cal

    return VerificationMetrics(
        eer=eer,
        eer_threshold=eer_threshold,
        roc_auc=auc,
        tar_at_far=tar_at_far,
        thresholds=thresholds,
        far=far,
        frr=frr,
        genuine_summary=summarize_scores(gen),
        impostor_summary=summarize_scores(imp),
        mean_time_ms=mean_time_ms,
        calibrated_threshold=calibrated_threshold,
        far_at_calibrated=far_cal,
        frr_at_calibrated=frr_cal,
        tar_at_calibrated=tar_cal,
    )
