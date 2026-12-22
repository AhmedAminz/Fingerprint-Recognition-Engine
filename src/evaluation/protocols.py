"""Reproducible, leakage-free evaluation protocols for FVC2004 B score matrices.

Operates on any ``(N, N)`` similarity matrix (classical minutiae or deep-learning
embedding similarity) computed independently within a single database namespace.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.classical.recognition import aggregate_template_scores
from src.classical.recognition_models import AggregationStrategy
from src.evaluation.identification import (
    ClosedSetMetrics,
    OpenSetMetrics,
    compute_closed_set_metrics,
    compute_open_set_metrics,
)
from src.evaluation.verification import (
    VerificationMetrics,
    calibrate_eer_threshold,
    evaluate_verification,
)


def _extract_pairwise_scores(
    matrix: np.ndarray,
    identity_ids: Sequence[str],
    row_indices: Sequence[int],
    col_indices: Sequence[int],
    exclude_diagonal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract genuine and impostor score vectors from specified row/col indices."""
    gen: list[float] = []
    imp: list[float] = []
    for r in row_indices:
        r_id = identity_ids[r]
        for c in col_indices:
            if exclude_diagonal and r == c:
                continue
            val = float(matrix[r, c])
            if identity_ids[c] == r_id:
                gen.append(val)
            else:
                imp.append(val)
    return np.asarray(gen, dtype=np.float64), np.asarray(imp, dtype=np.float64)


def _build_identity_score_matrix(
    matrix: np.ndarray,
    identity_ids: Sequence[str],
    probe_indices: Sequence[int],
    gallery_indices: Sequence[int],
    gallery_identities: Sequence[str],
    aggregation: AggregationStrategy = "max",
    exclude_self: bool = False,
) -> np.ndarray:
    """Aggregate template-level scores into a ``(len(probe_indices), len(gallery_identities))`` matrix."""
    gal_by_id: dict[str, list[int]] = {gid: [] for gid in gallery_identities}
    for g_idx in gallery_indices:
        gid = identity_ids[g_idx]
        if gid in gal_by_id:
            gal_by_id[gid].append(g_idx)

    out = np.zeros((len(probe_indices), len(gallery_identities)), dtype=np.float64)
    for row_pos, p_idx in enumerate(probe_indices):
        for col_pos, gid in enumerate(gallery_identities):
            c_indices = [
                g_idx for g_idx in gal_by_id[gid] if not (exclude_self and g_idx == p_idx)
            ]
            if not c_indices:
                out[row_pos, col_pos] = 0.0
            else:
                vals = [float(matrix[p_idx, g_idx]) for g_idx in c_indices]
                out[row_pos, col_pos] = aggregate_template_scores(vals, strategy=aggregation)
    return out


def evaluate_score_matrix_protocol(
    score_matrix: np.ndarray,
    identity_ids: Sequence[str],
    impression_ids: Sequence[int],
    gallery_imps: tuple[int, ...] = (1, 2, 3, 4),
    probe_imps: tuple[int, ...] = (5, 6, 7, 8),
    aggregation: AggregationStrategy = "max",
    mean_pair_time_ms: float | None = None,
    unknown_holdout_size: int = 2,
) -> dict[str, Any]:
    """Run full leakage-free verification + identification evaluation on a score matrix.

    Threshold calibration strictly uses **internal gallery-vs-gallery pairs**
    (excluding self comparisons) so test probes never influence the decision
    threshold. Open-set identification uses rotating leave-``unknown_holdout_size``-
    identities-out folds across all identities.
    """
    mat = np.asarray(score_matrix, dtype=np.float64)
    n = len(identity_ids)
    if mat.shape != (n, n):
        raise ValueError(f"Expected square matrix ({n}, {n}), got {mat.shape}.")
    if set(gallery_imps) & set(probe_imps):
        raise ValueError("gallery_imps and probe_imps must be disjoint to avoid leakage.")

    gal_indices = [i for i, imp in enumerate(impression_ids) if imp in gallery_imps]
    prb_indices = [i for i, imp in enumerate(impression_ids) if imp in probe_imps]
    if not gal_indices or not prb_indices:
        raise ValueError("Both gallery and probe splits must be non-empty.")

    all_identities = sorted({identity_ids[i] for i in gal_indices})
    probe_identities = [identity_ids[i] for i in prb_indices]

    # 1. Pairwise verification with validation threshold from gallery-vs-gallery pairs
    val_gen_pair, val_imp_pair = _extract_pairwise_scores(
        mat, identity_ids, gal_indices, gal_indices, exclude_diagonal=True
    )
    val_thr_pair = calibrate_eer_threshold(val_gen_pair, val_imp_pair)
    test_gen_pair, test_imp_pair = _extract_pairwise_scores(
        mat, identity_ids, prb_indices, gal_indices, exclude_diagonal=False
    )
    ver_pair: VerificationMetrics = evaluate_verification(
        test_gen_pair,
        test_imp_pair,
        calibrated_threshold=val_thr_pair,
        mean_time_ms=mean_pair_time_ms,
    )

    # 2. Aggregated (multi-template) verification with LOO-gallery validation threshold
    val_id_mat = _build_identity_score_matrix(
        mat, identity_ids, gal_indices, gal_indices, all_identities, aggregation, exclude_self=True
    )
    val_gen_agg: list[float] = []
    val_imp_agg: list[float] = []
    for r_pos, g_idx in enumerate(gal_indices):
        true_id = identity_ids[g_idx]
        for c_pos, gid in enumerate(all_identities):
            if gid == true_id:
                val_gen_agg.append(float(val_id_mat[r_pos, c_pos]))
            else:
                val_imp_agg.append(float(val_id_mat[r_pos, c_pos]))
    val_thr_agg = calibrate_eer_threshold(np.asarray(val_gen_agg), np.asarray(val_imp_agg))

    id_score_mat = _build_identity_score_matrix(
        mat, identity_ids, prb_indices, gal_indices, all_identities, aggregation, exclude_self=False
    )
    test_gen_agg: list[float] = []
    test_imp_agg: list[float] = []
    for r_pos, pid in enumerate(probe_identities):
        for c_pos, gid in enumerate(all_identities):
            if gid == pid:
                test_gen_agg.append(float(id_score_mat[r_pos, c_pos]))
            else:
                test_imp_agg.append(float(id_score_mat[r_pos, c_pos]))
    mean_search_ms = (
        None if mean_pair_time_ms is None else float(mean_pair_time_ms) * len(gal_indices)
    )
    ver_agg: VerificationMetrics = evaluate_verification(
        np.asarray(test_gen_agg),
        np.asarray(test_imp_agg),
        calibrated_threshold=val_thr_agg,
        mean_time_ms=mean_search_ms,
    )

    # 3. Closed-set identification (1:N)
    closed_set: ClosedSetMetrics = compute_closed_set_metrics(
        id_score_mat,
        probe_identities=probe_identities,
        gallery_identities=all_identities,
        mean_search_time_ms=mean_search_ms,
    )

    # 4. Rotating open-set identification (leave-k-identities-out across all 10 identities)
    k = max(1, min(unknown_holdout_size, len(all_identities) - 1))
    known_rows: list[np.ndarray] = []
    known_labels: list[int] = []  # column index inside fold-specific gallery
    unk_rows: list[np.ndarray] = []
    all_fold_gal_ids: list[str] = []
    # For consistent column mapping across folds, evaluate fold metrics and average curves
    fpir_folds: list[np.ndarray] = []
    fnir_folds: list[np.ndarray] = []
    thr_grid = np.linspace(
        float(np.min(id_score_mat)) - 1e-6,
        float(np.max(id_score_mat)) + 1e-6,
        300,
        dtype=np.float64,
    )
    fpir_at_cal_folds: list[float] = []
    fnir_at_cal_folds: list[float] = []
    total_known = 0
    total_unk = 0

    for start in range(0, len(all_identities), k):
        unk_ids = set(all_identities[start : start + k])
        fold_gal_ids = [gid for gid in all_identities if gid not in unk_ids]
        if not fold_gal_ids:
            continue
        col_idxs = [all_identities.index(gid) for gid in fold_gal_ids]
        k_mask = [i for i, pid in enumerate(probe_identities) if pid not in unk_ids]
        u_mask = [i for i, pid in enumerate(probe_identities) if pid in unk_ids]
        if not k_mask or not u_mask:
            continue
        k_mat = id_score_mat[np.ix_(k_mask, col_idxs)]
        u_mat = id_score_mat[np.ix_(u_mask, col_idxs)]
        k_pids = [probe_identities[i] for i in k_mask]

        k_max = np.max(k_mat, axis=1)
        u_max = np.max(u_mat, axis=1)
        k_correct = np.array(
            [
                fold_gal_ids[min(range(len(fold_gal_ids)), key=lambda c: (-k_mat[r, c], fold_gal_ids[c]))]
                == k_pids[r]
                for r in range(len(k_pids))
            ],
            dtype=bool,
        )
        fpir_folds.append(np.array([float(np.mean(u_max >= t)) for t in thr_grid]))
        fnir_folds.append(np.array([float(np.mean((~k_correct) | (k_max < t))) for t in thr_grid]))
        fpir_at_cal_folds.append(float(np.mean(u_max >= val_thr_agg)))
        fnir_at_cal_folds.append(float(np.mean((~k_correct) | (k_max < val_thr_agg))))
        total_known += len(k_mask)
        total_unk += len(u_mask)

    mean_fpir = np.mean(np.vstack(fpir_folds), axis=0)
    mean_fnir = np.mean(np.vstack(fnir_folds), axis=0)
    fnir_at_fpir: dict[str, float] = {}
    for target in (0.05, 0.10, 0.20):
        mask = mean_fpir <= target + 1e-12
        val = float(np.min(mean_fnir[mask])) if np.any(mask) else 1.0
        key = f"fnir_at_fpir_{target:.2f}".rstrip("0").rstrip(".")
        fnir_at_fpir[key] = val

    open_set = OpenSetMetrics(
        thresholds=thr_grid,
        fpir=mean_fpir,
        fnir=mean_fnir,
        num_known_probes=total_known,
        num_unknown_probes=total_unk,
        gallery_size=len(all_identities) - k,
        fnir_at_fpir=fnir_at_fpir,
        calibrated_threshold=val_thr_agg,
        fpir_at_calibrated=float(np.mean(fpir_at_cal_folds)),
        fnir_at_calibrated=float(np.mean(fnir_at_cal_folds)),
    )

    return {
        "gallery_imps": list(gallery_imps),
        "probe_imps": list(probe_imps),
        "aggregation": aggregation,
        "verification_pairwise": ver_pair,
        "verification_aggregated": ver_agg,
        "closed_set": closed_set,
        "open_set": open_set,
        "summary": {
            "gallery_imps": list(gallery_imps),
            "probe_imps": list(probe_imps),
            "aggregation": aggregation,
            "verification_pairwise": ver_pair.to_summary_dict(),
            "verification_aggregated": ver_agg.to_summary_dict(),
            "closed_set": closed_set.to_summary_dict(),
            "open_set": open_set.to_summary_dict(),
        },
    }
