"""Engine-agnostic closed-set and open-set identification evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ClosedSetMetrics:
    """Closed-set 1:N identification metrics including full CMC curve."""

    rank1: float
    rank5: float
    cmc: np.ndarray
    gallery_size: int
    num_probes: int
    rank5_random_baseline: float
    mean_search_time_ms: float | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rank1": round(float(self.rank1), 6),
            "rank1_pct": round(float(self.rank1) * 100.0, 2),
            "rank5": round(float(self.rank5), 6),
            "rank5_pct": round(float(self.rank5) * 100.0, 2),
            "rank5_random_baseline": round(float(self.rank5_random_baseline), 4),
            "gallery_size": int(self.gallery_size),
            "num_probes": int(self.num_probes),
            "cmc": [round(float(v), 6) for v in self.cmc.tolist()],
            "mean_search_time_ms": (
                None if self.mean_search_time_ms is None else round(float(self.mean_search_time_ms), 4)
            ),
            "rank5_note": (
                f"With gallery_size={self.gallery_size}, random guessing yields "
                f"Rank-5={self.rank5_random_baseline * 100.0:.1f}%."
            ),
        }


@dataclass(frozen=True)
class OpenSetMetrics:
    """Open-set 1:N identification metrics (FPIR vs FNIR trade-off)."""

    thresholds: np.ndarray
    fpir: np.ndarray
    fnir: np.ndarray
    num_known_probes: int
    num_unknown_probes: int
    gallery_size: int
    fnir_at_fpir: dict[str, float]
    calibrated_threshold: float | None = None
    fpir_at_calibrated: float | None = None
    fnir_at_calibrated: float | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "num_known_probes": int(self.num_known_probes),
            "num_unknown_probes": int(self.num_unknown_probes),
            "gallery_size": int(self.gallery_size),
            "fnir_at_fpir": {k: round(float(v), 6) for k, v in self.fnir_at_fpir.items()},
        }
        if self.calibrated_threshold is not None:
            data["calibrated_operating_point"] = {
                "threshold": round(float(self.calibrated_threshold), 6),
                "fpir": round(float(self.fpir_at_calibrated or 0.0), 6),
                "fnir": round(float(self.fnir_at_calibrated or 0.0), 6),
            }
        return data

    def curves_dict(self) -> dict[str, np.ndarray]:
        return {
            "thresholds": self.thresholds,
            "fpir": self.fpir,
            "fnir": self.fnir,
        }


def compute_closed_set_metrics(
    score_matrix: np.ndarray,
    probe_identities: Sequence[str],
    gallery_identities: Sequence[str],
    mean_search_time_ms: float | None = None,
) -> ClosedSetMetrics:
    """Compute Rank-1, Rank-5, and full CMC curve from an identity-level score matrix.

    Args:
        score_matrix: Shape ``(num_probes, num_gallery_identities)`` containing
            aggregated similarity scores (higher is better).
        probe_identities: True identity ID for each probe row.
        gallery_identities: Identity ID for each gallery column (must be unique).
    """
    mat = np.asarray(score_matrix, dtype=np.float64)
    n_probes, n_gal = mat.shape
    if n_probes == 0 or n_gal == 0:
        raise ValueError("score_matrix must be non-empty.")
    if len(probe_identities) != n_probes:
        raise ValueError("Length of probe_identities must match score_matrix rows.")
    if len(gallery_identities) != n_gal:
        raise ValueError("Length of gallery_identities must match score_matrix columns.")
    if len(set(gallery_identities)) != n_gal:
        raise ValueError("gallery_identities must be unique.")

    gal_index = {ident: idx for idx, ident in enumerate(gallery_identities)}
    # Deterministic ranking: score descending, then gallery_identities ascending.
    ranks: list[int] = []
    for row_idx in range(n_probes):
        true_ident = probe_identities[row_idx]
        if true_ident not in gal_index:
            raise ValueError(f"Closed-set probe identity {true_ident!r} is missing from gallery.")
        order = sorted(
            range(n_gal),
            key=lambda g_idx: (-mat[row_idx, g_idx], gallery_identities[g_idx]),
        )
        rank = order.index(gal_index[true_ident]) + 1  # 1-based
        ranks.append(rank)

    ranks_arr = np.asarray(ranks, dtype=np.int32)
    cmc = np.array([float(np.mean(ranks_arr <= k)) for k in range(1, n_gal + 1)], dtype=np.float64)
    rank5_idx = min(4, n_gal - 1)
    return ClosedSetMetrics(
        rank1=float(cmc[0]),
        rank5=float(cmc[rank5_idx]),
        cmc=cmc,
        gallery_size=n_gal,
        num_probes=n_probes,
        rank5_random_baseline=min(5, n_gal) / float(n_gal),
        mean_search_time_ms=mean_search_time_ms,
    )


def compute_open_set_metrics(
    known_scores: np.ndarray,
    known_probe_identities: Sequence[str],
    unknown_scores: np.ndarray,
    gallery_identities: Sequence[str],
    calibrated_threshold: float | None = None,
    fpir_targets: Sequence[float] = (0.05, 0.10, 0.20),
    num_thresholds: int = 300,
) -> OpenSetMetrics:
    """Compute open-set FPIR and FNIR curves across acceptance thresholds.

    - ``FPIR(t)``: fraction of unknown probes whose highest gallery score ``>= t``.
    - ``FNIR(t)``: fraction of known probes that are either misidentified at Rank-1
      OR rejected because their highest gallery score ``< t``.
    """
    k_mat = np.asarray(known_scores, dtype=np.float64)
    u_mat = np.asarray(unknown_scores, dtype=np.float64)
    n_known, n_gal = k_mat.shape
    n_unk = u_mat.shape[0]
    if n_known == 0 or n_unk == 0 or n_gal == 0:
        raise ValueError("Both known_scores and unknown_scores must be non-empty.")
    if u_mat.shape[1] != n_gal:
        raise ValueError("unknown_scores columns must match gallery size.")

    known_max = np.max(k_mat, axis=1)
    unk_max = np.max(u_mat, axis=1)

    known_rank1_correct = np.zeros(n_known, dtype=bool)
    for r in range(n_known):
        best_col = min(range(n_gal), key=lambda c: (-k_mat[r, c], gallery_identities[c]))
        known_rank1_correct[r] = gallery_identities[best_col] == known_probe_identities[r]

    all_max = np.concatenate([known_max, unk_max])
    lo = float(np.min(all_max)) - 1e-6
    hi = float(np.max(all_max)) + 1e-6
    thresholds = np.linspace(lo, hi, num_thresholds, dtype=np.float64)

    fpir = np.array([float(np.mean(unk_max >= t)) for t in thresholds], dtype=np.float64)
    fnir = np.array(
        [float(np.mean((~known_rank1_correct) | (known_max < t))) for t in thresholds],
        dtype=np.float64,
    )

    fnir_at_fpir: dict[str, float] = {}
    for target in fpir_targets:
        mask = fpir <= target + 1e-12
        val = float(np.min(fnir[mask])) if np.any(mask) else 1.0
        key = f"fnir_at_fpir_{target:.2f}".rstrip("0").rstrip(".")
        fnir_at_fpir[key] = val

    fpir_cal: float | None = None
    fnir_cal: float | None = None
    if calibrated_threshold is not None:
        t = float(calibrated_threshold)
        fpir_cal = float(np.mean(unk_max >= t))
        fnir_cal = float(np.mean((~known_rank1_correct) | (known_max < t)))

    return OpenSetMetrics(
        thresholds=thresholds,
        fpir=fpir,
        fnir=fnir,
        num_known_probes=n_known,
        num_unknown_probes=n_unk,
        gallery_size=n_gal,
        fnir_at_fpir=fnir_at_fpir,
        calibrated_threshold=calibrated_threshold,
        fpir_at_calibrated=fpir_cal,
        fnir_at_calibrated=fnir_cal,
    )
