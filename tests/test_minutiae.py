"""Unit and integration tests for CN minutiae extraction, validation, and templates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.classical import (
    ExtractionConfig,
    FingerprintTemplate,
    Minutia,
    ValidationConfig,
    compute_crossing_number_map,
    extract_and_build_template,
    extract_minutiae_cn,
    load_database_templates,
    load_template,
    save_template,
    validate_minutiae,
)
from src.preprocessing import load_cached_preprocessing

CACHE_ROOT = Path("data/processed/default_hwj_v1")


def _angle_diff_deg(a: float, b: float) -> float:
    diff = abs((a - b) % (2.0 * np.pi))
    return float(np.degrees(min(diff, 2.0 * np.pi - diff)))


def test_crossing_number_synthetic_patterns() -> None:
    skel = np.zeros((30, 30), dtype=np.uint8)
    # Isolated pixel (CN=0)
    skel[5, 5] = 1
    # Horizontal ridge segment: endings (CN=1), interior (CN=2)
    skel[12, 5:15] = 1
    # T-junction bifurcation at (22, 15) (CN=3)
    skel[22, 8:23] = 1
    skel[16:22, 15] = 1
    # 4-way crossing at (22, 26) (CN=4)
    skel[22, 24:29] = 1
    skel[20:25, 26] = 1

    cn = compute_crossing_number_map(skel)
    assert cn[0, 0] == -1
    assert cn[5, 5] == 0
    assert cn[12, 5] == 1
    assert cn[12, 14] == 1
    assert cn[12, 10] == 2
    assert cn[22, 15] == 3
    assert cn[22, 26] == 4


def test_extract_minutiae_ending_and_bifurcation_orientations() -> None:
    skel = np.zeros((50, 50), dtype=np.uint8)
    # Horizontal ridge from x=10 to x=30 at y=10:
    # Left ending at (x=10, y=10) traces RIGHT (0 rad)
    # Right ending at (x=30, y=10) traces LEFT (pi rad)
    skel[10, 10:31] = 1
    res = extract_minutiae_cn(skel, config=ExtractionConfig(trace_steps=6))
    endings = {(int(m.x), int(m.y)): m for m in res.candidates if m.minutiae_type == "ending"}
    assert (10, 10) in endings and (30, 10) in endings
    assert _angle_diff_deg(endings[(10, 10)].orientation, 0.0) < 1.0
    assert _angle_diff_deg(endings[(30, 10)].orientation, np.pi) < 1.0

    # Y-like bifurcation: stem going RIGHT (+x, 0 rad), two forks going up-left and down-left
    skel2 = np.zeros((50, 50), dtype=np.uint8)
    skel2[25, 25:40] = 1
    for step in range(1, 12):
        skel2[25 - step, 25 - step] = 1
        skel2[25 + step, 25 - step] = 1
    res2 = extract_minutiae_cn(skel2, config=ExtractionConfig(trace_steps=8))
    bifs = [m for m in res2.candidates if m.minutiae_type == "bifurcation"]
    assert len(bifs) == 1
    assert (int(bifs[0].x), int(bifs[0].y)) == (25, 25)
    assert _angle_diff_deg(bifs[0].orientation, 0.0) < 5.0


def test_validate_minutiae_pointwise_and_structural_rules() -> None:
    skel = np.zeros((80, 80), dtype=np.uint8)
    roi = np.ones((80, 80), dtype=np.uint8)
    roi[:8, :] = 0
    coh = np.full((80, 80), 0.8, dtype=np.float32)

    # Long horizontal ridge in safe interior (size > 15)
    skel[40, 20:60] = 1
    # Small isolated fragment (size = 4 < 15)
    skel[25, 25:29] = 1
    # Low coherence patch
    coh[40, 20] = 0.05

    # Spur off ridge at x=35 (length 5 <= 12)
    skel[40:46, 35] = 1

    # Broken ridge: gap of 6 px between endings at (45, 55) and (51, 55)
    skel[55, 25:46] = 1
    skel[55, 51:70] = 1

    # Two close valid-type endings far from gap (testing same_type_cluster keeps best)
    candidates = [
        Minutia(20, 40, "ending", 0.0, quality=0.9),       # low_coherence
        Minutia(2, 40, "ending", 0.0, quality=0.9),        # image_border
        Minutia(40, 10, "ending", 0.0, quality=0.9),       # roi_border (dist=2 < 10)
        Minutia(25, 25, "ending", 0.0, quality=0.9),       # small_component
        Minutia(35, 45, "ending", 1.5 * np.pi, quality=0.8),     # spur ending
        Minutia(35, 40, "bifurcation", 0.0, quality=0.8),        # spur bifurcation
        Minutia(45, 55, "ending", np.pi, quality=0.8),     # broken_ridge left
        Minutia(51, 55, "ending", 0.0, quality=0.8),       # broken_ridge right
        Minutia(50, 22, "ending", 0.0, quality=0.95),      # kept (higher quality)
        Minutia(52, 22, "ending", 0.0, quality=0.50),      # same_type_cluster (dist=2 < 4)
        Minutia(58, 22, "ending", 0.0, quality=0.85),      # kept (dist=8 >= 4, NOT pruned!)
    ]
    # Mark skeleton foreground for the last three synthetic cluster minutiae on a long line
    skel[22, 40:70] = 1

    val = validate_minutiae(candidates, skel, roi, coh, ValidationConfig())
    kept_coords = {(int(m.x), int(m.y)) for m in val.validated}
    assert kept_coords == {(50, 22), (58, 22)}
    assert val.rejection_counts["low_coherence"] == 1
    assert val.rejection_counts["image_border"] == 1
    assert val.rejection_counts["roi_border"] == 1
    assert val.rejection_counts["small_component"] == 1
    assert val.rejection_counts["spur"] == 2
    assert val.rejection_counts["broken_ridge"] == 2
    assert val.rejection_counts["same_type_cluster"] == 1


def test_template_serialization_and_namespace_isolation(tmp_path: Path) -> None:
    m1 = Minutia(12.0, 24.0, "ending", 0.5, 0.9)
    m2 = Minutia(30.0, 40.0, "bifurcation", 2.1, 0.8)
    t_db1 = FingerprintTemplate(
        template_id="DB1_B/101_1.tif",
        identity_id="DB1_B/101",
        database_name="DB1_B",
        source_record_id="DB1_B/101_1.tif",
        image_height=480,
        image_width=640,
        minutiae=(m1, m2),
        quality_summary={"num_validated": 2},
    )
    t_db1_imp2 = FingerprintTemplate(
        template_id="DB1_B/101_2.tif",
        identity_id="DB1_B/101",
        database_name="DB1_B",
        source_record_id="DB1_B/101_2.tif",
        image_height=480,
        image_width=640,
        minutiae=(m1,),
    )
    t_db2 = FingerprintTemplate(
        template_id="DB2_B/101_1.tif",
        identity_id="DB2_B/101",
        database_name="DB2_B",
        source_record_id="DB2_B/101_1.tif",
        image_height=364,
        image_width=328,
        minutiae=(m2,),
    )

    p1 = save_template(t_db1, templates_dir=tmp_path)
    save_template(t_db1_imp2, templates_dir=tmp_path)
    p2 = save_template(t_db2, templates_dir=tmp_path)
    assert p1 != p2

    loaded = load_template("DB1_B/101_1.tif", templates_dir=tmp_path)
    assert loaded == t_db1
    assert loaded.num_endings == 1
    assert loaded.num_bifurcations == 1
    assert loaded.coordinates().shape == (2, 2)
    assert loaded.orientations().shape == (2,)
    assert loaded.types().tolist() == [0, 1]
    assert loaded.qualities().shape == (2,)

    db1_all = load_database_templates("DB1_B", templates_dir=tmp_path)
    assert len(db1_all) == 2  # separate impressions preserved, not merged


@pytest.mark.skipif(not CACHE_ROOT.exists(), reason="Cached preprocessing outputs not present")
@pytest.mark.parametrize("db_name", ["DB1_B", "DB2_B", "DB3_B"])
def test_extract_and_validate_on_real_cached_samples(db_name: str) -> None:
    arrs, _ = load_cached_preprocessing(f"{db_name}/101_1.tif")
    tpl, ext, val = extract_and_build_template(
        skeleton=arrs["skeleton"],
        roi_mask=arrs["roi_mask"],
        orientation_field=arrs["orientation"],
        coherence_map=arrs["orientation_coherence"],
        record_id=f"{db_name}/101_1.tif",
        identity_id=f"{db_name}/101",
        database_name=db_name,
    )
    assert len(ext.candidates) > tpl.num_minutiae > 5
    assert tpl.num_minutiae == len(val.validated)
    assert np.all((tpl.orientations() >= 0.0) & (tpl.orientations() < 2.0 * np.pi))
    assert np.all((tpl.qualities() >= 0.0) & (tpl.qualities() <= 1.0))
