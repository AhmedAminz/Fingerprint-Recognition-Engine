"""Unit and integration tests for 1:1 verification and 1:N identification modes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.classical import (
    UNKNOWN_IDENTITY,
    FingerprintTemplate,
    MatcherConfig,
    Minutia,
    aggregate_template_scores,
    group_gallery_by_identity,
    identify_probe,
    load_database_templates,
    verify_identity,
)

TEMPLATE_ROOT = Path("data/templates/cn_hwj_v1")


def _make_template(
    db: str,
    finger: str,
    imp: int,
    pts: np.ndarray,
    orientations: np.ndarray,
) -> FingerprintTemplate:
    tid = f"{db}/{finger}_{imp}.tif"
    minutiae = tuple(
        Minutia(float(pts[i, 0]), float(pts[i, 1]), "ending", float(orientations[i]), 0.9)
        for i in range(len(pts))
    )
    return FingerprintTemplate(
        template_id=tid,
        identity_id=f"{db}/{finger}",
        database_name=db,
        source_record_id=tid,
        image_height=200,
        image_width=200,
        minutiae=minutiae,
    )


def _synthetic_gallery() -> tuple[list[FingerprintTemplate], FingerprintTemplate, FingerprintTemplate]:
    rng = np.random.default_rng(10)
    base1 = rng.uniform(30, 170, size=(18, 2)).astype(np.float32)
    ori1 = rng.uniform(0, 2 * np.pi, size=(18,)).astype(np.float32)
    base2 = rng.uniform(30, 170, size=(18, 2)).astype(np.float32)
    ori2 = rng.uniform(0, 2 * np.pi, size=(18,)).astype(np.float32)
    base_unk = rng.uniform(30, 170, size=(18, 2)).astype(np.float32)
    ori_unk = rng.uniform(0, 2 * np.pi, size=(18,)).astype(np.float32)

    gallery = [
        _make_template("DB1_B", "101", 1, base1, ori1),
        _make_template("DB1_B", "101", 2, base1 + 3.0, ori1),
        _make_template("DB1_B", "102", 1, base2, ori2),
        _make_template("DB1_B", "102", 2, base2 - 2.0, ori2),
    ]
    probe_known = _make_template("DB1_B", "101", 5, base1 + 1.0, ori1)
    probe_unknown = _make_template("DB1_B", "109", 5, base_unk, ori_unk)
    return gallery, probe_known, probe_unknown


def test_aggregate_template_scores() -> None:
    scores = [0.2, 0.5, 0.9]
    assert np.isclose(aggregate_template_scores(scores, "max"), 0.9)
    assert np.isclose(aggregate_template_scores(scores, "mean"), (0.2 + 0.5 + 0.9) / 3.0)
    assert np.isclose(aggregate_template_scores(scores, "top_2_mean"), 0.7)
    with pytest.raises(ValueError):
        aggregate_template_scores([], "max")
    with pytest.raises(ValueError, match="Unsupported aggregation strategy"):
        aggregate_template_scores(scores, "median")  # type: ignore[arg-type]


def test_namespace_isolation_guards() -> None:
    gallery, probe_known, _ = _synthetic_gallery()
    cross_db_tpl = FingerprintTemplate(
        "DB2_B/101_1.tif", "DB2_B/101", "DB2_B", "DB2_B/101_1.tif", 200, 200, ()
    )
    with pytest.raises(ValueError, match="mixes multiple databases"):
        group_gallery_by_identity(gallery + [cross_db_tpl])
    with pytest.raises(ValueError, match="Database namespace mismatch"):
        verify_identity(cross_db_tpl, "DB1_B/101", gallery, threshold=0.3)
    with pytest.raises(ValueError, match="Database namespace mismatch"):
        identify_probe(cross_db_tpl, gallery, mode="closed_set")
    with pytest.raises(KeyError, match="not found in gallery"):
        verify_identity(probe_known, "DB1_B/999", gallery, threshold=0.3)


def test_verification_accepts_genuine_and_rejects_impostor() -> None:
    gallery, probe_known, probe_unknown = _synthetic_gallery()
    vr_gen = verify_identity(probe_known, "DB1_B/101", gallery, threshold=0.5)
    vr_imp = verify_identity(probe_known, "DB1_B/102", gallery, threshold=0.5)
    vr_unk = verify_identity(probe_unknown, "DB1_B/101", gallery, threshold=0.5)
    assert vr_gen.accepted is True
    assert vr_gen.similarity_score > 0.9
    assert vr_gen.num_enrolled_templates == 2
    assert len(vr_gen.template_scores) == 2
    assert vr_imp.accepted is False
    assert vr_unk.accepted is False


def test_identification_closed_and_open_set_unknown_rejection() -> None:
    gallery, probe_known, probe_unknown = _synthetic_gallery()

    res_closed = identify_probe(probe_known, gallery, mode="closed_set")
    assert res_closed.is_unknown is False
    assert res_closed.predicted_identity == "DB1_B/101"
    assert [c.rank for c in res_closed.candidates] == [1, 2]
    assert res_closed.candidates[0].similarity_score > res_closed.candidates[1].similarity_score

    res_open_known = identify_probe(probe_known, gallery, mode="open_set", threshold=0.5)
    assert res_open_known.is_unknown is False
    assert res_open_known.predicted_identity == "DB1_B/101"

    res_open_unk = identify_probe(probe_unknown, gallery, mode="open_set", threshold=0.5)
    assert res_open_unk.is_unknown is True
    assert res_open_unk.predicted_identity == UNKNOWN_IDENTITY

    # Closed-set forces a match even for an unknown probe
    res_closed_unk = identify_probe(probe_unknown, gallery, mode="closed_set", top_k=1)
    assert res_closed_unk.is_unknown is False
    assert len(res_closed_unk.candidates) == 1

    with pytest.raises(ValueError, match="threshold must be provided"):
        identify_probe(probe_known, gallery, mode="open_set")


@pytest.mark.skipif(not TEMPLATE_ROOT.exists(), reason="Saved M2 templates not present")
def test_real_db3_verification_and_identification() -> None:
    tpls = load_database_templates("DB3_B")
    gallery = [t for t in tpls if int(t.template_id.split("_")[-1].split(".")[0]) <= 4]
    probe = next(t for t in tpls if t.template_id == "DB3_B/101_5.tif")
    cfg = MatcherConfig(require_same_type=True)

    vr = verify_identity(probe, "DB3_B/101", gallery, threshold=0.20, matcher_config=cfg)
    assert vr.accepted is True
    assert vr.best_match is not None

    ir = identify_probe(probe, gallery, mode="open_set", threshold=0.20, matcher_config=cfg, top_k=5)
    assert ir.predicted_identity == "DB3_B/101"
    assert ir.is_unknown is False
    assert len(ir.candidates) == 5
