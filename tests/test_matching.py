"""Unit and integration tests for classical minutiae matching algorithms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.classical import (
    FingerprintTemplate,
    MatcherConfig,
    Minutia,
    RigidTransform,
    load_template,
    match_baseline_centroid,
    match_hough_alignment,
    match_ransac_edge,
    match_templates,
)

TEMPLATE_ROOT = Path("data/templates/cn_hwj_v1")


def _synthetic_template(
    template_id: str,
    pts: np.ndarray,
    orientations: np.ndarray,
    types: list[str],
) -> FingerprintTemplate:
    minutiae = tuple(
        Minutia(float(pts[i, 0]), float(pts[i, 1]), types[i], float(orientations[i] % (2.0 * np.pi)), 0.9)
        for i in range(len(pts))
    )
    return FingerprintTemplate(
        template_id=template_id,
        identity_id=template_id.split("_")[0],
        database_name="DB1_B",
        source_record_id=template_id,
        image_height=300,
        image_width=300,
        minutiae=minutiae,
    )


def _make_base_minutiae(n: int = 24, seed: int = 7) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(60.0, 240.0, size=(n, 2)).astype(np.float32)
    orientations = rng.uniform(0.0, 2.0 * np.pi, size=(n,)).astype(np.float32)
    types = ["ending" if i % 2 == 0 else "bifurcation" for i in range(n)]
    return pts, orientations, types


def test_empty_template_returns_zero_score() -> None:
    empty = FingerprintTemplate("DB1_B/e.tif", "DB1_B/101", "DB1_B", "DB1_B/e.tif", 100, 100, ())
    pts, ori, types = _make_base_minutiae(8)
    full = _synthetic_template("DB1_B/f.tif", pts, ori, types)
    for method in ("baseline_centroid", "hough_alignment", "ransac_edge"):
        res = match_templates(empty, full, method=method)
        assert res.similarity_score == 0.0
        assert res.num_matched == 0
        assert res.transform is None


def test_exact_translation_all_matchers() -> None:
    pts, ori, types = _make_base_minutiae(20, seed=1)
    probe = _synthetic_template("DB1_B/101_1.tif", pts, ori, types)
    t_true = RigidTransform(rotation_rad=0.0, tx=25.0, ty=-18.0)
    gallery = _synthetic_template("DB1_B/101_2.tif", t_true.apply_points(pts), ori, types)
    for method in ("baseline_centroid", "hough_alignment", "ransac_edge"):
        res = match_templates(probe, gallery, method=method)
        assert res.num_matched == 20
        assert np.isclose(res.similarity_score, 1.0)
        assert len({p.probe_idx for p in res.matched_pairs}) == res.num_matched
        assert len({p.gallery_idx for p in res.matched_pairs}) == res.num_matched


@pytest.mark.parametrize("method", ["hough_alignment", "ransac_edge"])
def test_rotation_and_translation_recovery_with_noise(method: str) -> None:
    rng = np.random.default_rng(123)
    pts, ori, types = _make_base_minutiae(26, seed=3)
    probe = _synthetic_template("DB1_B/101_1.tif", pts, ori, types)

    rot_deg = 22.0
    t_true = RigidTransform(rotation_rad=float(np.radians(rot_deg)), tx=35.0, ty=-28.0)
    g_pts = t_true.apply_points(pts) + rng.normal(0.0, 1.2, size=pts.shape).astype(np.float32)
    g_ori = t_true.apply_orientations(ori) + rng.normal(0.0, np.radians(2.0), size=ori.shape).astype(np.float32)
    # Add 5 outlier minutiae to gallery.
    extra_pts = rng.uniform(40.0, 280.0, size=(5, 2)).astype(np.float32)
    extra_ori = rng.uniform(0.0, 2.0 * np.pi, size=(5,)).astype(np.float32)
    gallery = _synthetic_template(
        "DB1_B/101_5.tif",
        np.vstack([g_pts, extra_pts]),
        np.concatenate([g_ori, extra_ori]),
        types + ["ending"] * 5,
    )

    res = match_templates(probe, gallery, method=method)
    assert res.num_matched >= 24
    assert res.similarity_score > 0.85
    assert res.transform is not None
    assert abs(res.transform.rotation_deg - rot_deg) < 2.5

    # Baseline centroid matcher (no rotation) must perform much worse.
    base = match_baseline_centroid(probe, gallery)
    assert res.similarity_score > base.similarity_score + 0.4


def test_type_compatibility_and_score_modes() -> None:
    pts, ori, _ = _make_base_minutiae(15, seed=9)
    probe = _synthetic_template("DB1_B/101_1.tif", pts, ori, ["ending"] * len(pts))
    gallery = _synthetic_template("DB1_B/101_2.tif", pts, ori, ["bifurcation"] * len(pts))

    strict = match_hough_alignment(probe, gallery, MatcherConfig(require_same_type=True))
    assert strict.num_matched == 0
    assert strict.similarity_score == 0.0

    tolerant = match_hough_alignment(
        probe,
        gallery,
        MatcherConfig(require_same_type=False, type_mismatch_weight=0.7, score_mode="dice"),
    )
    assert tolerant.num_matched == 15
    assert np.isclose(tolerant.similarity_score, 0.7)

    with pytest.raises(ValueError, match="Unsupported score_mode"):
        match_baseline_centroid(probe, gallery, MatcherConfig(score_mode="invalid"))
    with pytest.raises(ValueError, match="Unknown matcher method"):
        match_templates(probe, gallery, method="unknown")


@pytest.mark.skipif(not TEMPLATE_ROOT.exists(), reason="Saved M2 templates not present")
@pytest.mark.parametrize("method", ["hough_alignment", "ransac_edge"])
def test_real_genuine_beats_impostor_db3(method: str) -> None:
    t_probe = load_template("DB3_B/101_1.tif")
    t_gen = load_template("DB3_B/101_5.tif")
    t_imp = load_template("DB3_B/102_1.tif")
    res_gen = match_templates(t_probe, t_gen, method=method)
    res_imp = match_templates(t_probe, t_imp, method=method)
    assert res_gen.similarity_score > res_imp.similarity_score
    assert res_gen.num_matched > res_imp.num_matched
