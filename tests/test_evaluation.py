"""Unit tests verifying evaluation metrics against controlled analytical cases."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.evaluation import (
    calibrate_eer_threshold,
    compute_closed_set_metrics,
    compute_eer,
    compute_open_set_metrics,
    evaluate_score_matrix_protocol,
    evaluate_verification,
)
from src.evaluation.plots import (
    plot_cmc_curve,
    plot_det_curve,
    plot_far_frr_eer,
    plot_open_set_curve,
    plot_roc_curve,
    plot_score_distributions,
    plot_timing_comparison,
)


def test_perfect_separation_verification() -> None:
    gen = np.array([0.8, 0.85, 0.9, 0.95])
    imp = np.array([0.1, 0.15, 0.2, 0.25])
    metrics = evaluate_verification(gen, imp)
    assert np.isclose(metrics.eer, 0.0)
    assert np.isclose(metrics.roc_auc, 1.0)
    assert np.isclose(metrics.tar_at_far["tar_at_far_0.01"], 1.0)


def test_eer_linear_interpolation_exact() -> None:
    thresholds = np.array([0.0, 0.5, 1.0])
    far = np.array([1.0, 0.4, 0.0])
    frr = np.array([0.0, 0.1, 1.0])
    # diff = [1.0, 0.3, -1.0]; crossing between 0.5 and 1.0 at alpha = 0.3 / 1.3
    alpha = 0.3 / 1.3
    expected_thr = 0.5 + alpha * 0.5
    expected_eer = 0.4 + alpha * (0.0 - 0.4)
    eer, thr = compute_eer(thresholds, far, frr)
    assert np.isclose(thr, expected_thr, atol=1e-6)
    assert np.isclose(eer, expected_eer, atol=1e-6)


def test_overlapping_distributions_and_calibration() -> None:
    val_gen = np.array([0.5, 0.6, 0.7, 0.8])
    val_imp = np.array([0.2, 0.3, 0.4, 0.5])
    thr = calibrate_eer_threshold(val_gen, val_imp)
    assert 0.45 <= thr <= 0.55

    test_gen = np.array([0.4, 0.7, 0.8, 0.9])
    test_imp = np.array([0.1, 0.2, 0.6, 0.3])
    m = evaluate_verification(test_gen, test_imp, calibrated_threshold=thr)
    assert m.calibrated_threshold == thr
    assert np.isclose(m.far_at_calibrated, np.mean(test_imp >= thr))
    assert np.isclose(m.frr_at_calibrated, np.mean(test_gen < thr))
    assert np.isclose(m.tar_at_calibrated, 1.0 - m.frr_at_calibrated)


def test_closed_set_cmc_controlled() -> None:
    gal = ["A", "B", "C", "D", "E", "F"]
    probes = ["A", "B", "C"]
    mat = np.array(
        [
            [0.9, 0.2, 0.1, 0.1, 0.1, 0.1],  # A -> rank 1
            [0.8, 0.7, 0.1, 0.1, 0.1, 0.1],  # B -> rank 2
            [0.8, 0.7, 0.5, 0.6, 0.1, 0.1],  # C -> rank 4
        ]
    )
    res = compute_closed_set_metrics(mat, probes, gal)
    assert np.isclose(res.rank1, 1.0 / 3.0)
    assert np.isclose(res.rank5, 1.0)
    assert np.isclose(res.cmc[1], 2.0 / 3.0)  # rank 2
    assert np.isclose(res.cmc[2], 2.0 / 3.0)  # rank 3
    assert np.isclose(res.cmc[3], 1.0)        # rank 4
    assert np.isclose(res.rank5_random_baseline, 5.0 / 6.0)


def test_open_set_fpir_fnir_perfect_separation() -> None:
    gal = ["A", "B", "C"]
    known_mat = np.array([[0.9, 0.1, 0.2], [0.1, 0.85, 0.1]])
    unk_mat = np.array([[0.2, 0.1, 0.15], [0.05, 0.25, 0.1]])
    res = compute_open_set_metrics(known_mat, ["A", "B"], unk_mat, gal, calibrated_threshold=0.5)
    assert np.isclose(res.fpir_at_calibrated, 0.0)
    assert np.isclose(res.fnir_at_calibrated, 0.0)


def test_protocol_rejects_overlap_and_runs_end_to_end() -> None:
    rng = np.random.default_rng(0)
    identities = [f"DB1_B/{101 + f}" for f in range(10) for _ in range(8)]
    impressions = [imp for _ in range(10) for imp in range(1, 9)]
    n = len(identities)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if identities[i] == identities[j]:
                mat[i, j] = rng.uniform(0.6, 0.95)
            else:
                mat[i, j] = rng.uniform(0.05, 0.35)

    with pytest.raises(ValueError, match="disjoint"):
        evaluate_score_matrix_protocol(mat, identities, impressions, gallery_imps=(1, 2, 3), probe_imps=(3, 4))

    res = evaluate_score_matrix_protocol(mat, identities, impressions, mean_pair_time_ms=10.0)
    assert np.isclose(res["closed_set"].rank1, 1.0)
    assert np.isclose(res["verification_pairwise"].roc_auc, 1.0)
    assert np.isclose(res["verification_aggregated"].eer, 0.0)
    assert np.isclose(res["open_set"].fpir_at_calibrated, 0.0)

    # Verify all plot helpers render cleanly without error
    figs = [
        plot_roc_curve({"synth": res["verification_pairwise"]}),
        plot_det_curve({"synth": res["verification_pairwise"]}),
        plot_far_frr_eer(res["verification_pairwise"]),
        plot_score_distributions(np.array([0.7, 0.8]), np.array([0.2, 0.3]), threshold=0.5),
        plot_cmc_curve({"synth": res["closed_set"]}),
        plot_open_set_curve({"synth": res["open_set"]}),
        plot_timing_comparison(["DB1_B", "DB2_B"], [10.0, 12.0]),
    ]
    for fig in figs:
        plt.close(fig)
