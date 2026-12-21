"""Unit and integration tests for the shared 8-stage preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from src.preprocessing import (
    STAGE_ORDER,
    BinarizationConfig,
    FrequencyConfig,
    NormalizationConfig,
    PreprocessingConfig,
    PreprocessingPipeline,
    binarize_image,
    build_gabor_kernel,
    enhance_gabor,
    enhanced_to_uint8,
    estimate_frequency,
    estimate_orientation,
    load_cached_preprocessing,
    load_config,
    load_grayscale,
    normalize_image,
    save_config,
    save_preprocessing_result,
    segment_roi,
    thin_zhang_suen,
)

REAL_DATASET_ROOT = Path("data/raw/fvc2004")


def _synthetic_ridge_image(
    theta: float,
    wavelength: float = 10.0,
    shape: tuple[int, int] = (160, 160),
    background: float | None = None,
) -> np.ndarray:
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    phase = 2.0 * np.pi * (-x * np.sin(theta) + y * np.cos(theta)) / wavelength
    img = 128.0 + 60.0 * np.cos(phase)
    if background is not None:
        img = img.copy()
        img[:28, :] = background
        img[-28:, :] = background
        img[:, :28] = background
        img[:, -28:] = background
    return np.clip(img, 0, 255).astype(np.uint8)


def _axial_error_deg(est: float, true: float) -> float:
    return float(
        abs(np.degrees(np.arctan2(np.sin(2.0 * (est - true)), np.cos(2.0 * (est - true)))) / 2.0)
    )


def test_config_round_trip(tmp_path: Path) -> None:
    cfg = PreprocessingConfig(name="custom_test")
    path = save_config(cfg, tmp_path / "cfg.json")
    loaded = load_config(path)
    assert loaded == cfg


def test_load_grayscale_modes() -> None:
    gray = np.full((16, 20), 120, dtype=np.uint8)
    assert load_grayscale(gray).shape == (16, 20)
    rgb = np.stack([gray, gray, gray], axis=-1)
    assert load_grayscale(rgb).shape == (16, 20)
    assert load_grayscale(rgb).dtype == np.uint8
    with pytest.raises(ValueError):
        load_grayscale(np.zeros((4, 4, 2), dtype=np.uint8))


def test_normalize_image_stats_and_flat_edge_case() -> None:
    img = _synthetic_ridge_image(0.0)
    cfg = NormalizationConfig(target_mean=100.0, target_variance=144.0)
    norm = normalize_image(img, cfg)
    assert norm.dtype == np.float32
    assert np.isclose(np.mean(norm), 100.0, atol=1e-2)
    assert np.isclose(np.std(norm), 12.0, atol=1e-2)

    flat = np.full((32, 32), 50, dtype=np.uint8)
    norm_flat = normalize_image(flat, cfg)
    assert np.allclose(norm_flat, 100.0)


@pytest.mark.parametrize("background", [255.0, 0.0])
def test_segment_roi_polarity_invariant(background: float) -> None:
    img = _synthetic_ridge_image(np.pi / 4, background=background)
    norm = normalize_image(img)
    roi, _ = segment_roi(norm)
    assert roi.dtype == np.uint8
    assert set(np.unique(roi)).issubset({0, 1})
    # Center fingerprint area must be foreground; outer corners must be background.
    assert roi[80, 80] == 1
    assert roi[0, 0] == 0
    assert roi[-1, -1] == 0


@pytest.mark.parametrize("theta_true", [0.0, np.pi / 4, np.pi / 2, 3.0 * np.pi / 4])
def test_estimate_orientation_accuracy(theta_true: float) -> None:
    img = _synthetic_ridge_image(theta_true, wavelength=10.0)
    ori, coh = estimate_orientation(normalize_image(img))
    assert ori.shape == img.shape
    assert np.all((ori >= 0.0) & (ori < np.pi))
    assert _axial_error_deg(float(ori[80, 80]), theta_true) < 0.5
    assert float(coh[80, 80]) > 0.98


@pytest.mark.parametrize("wavelength", [8.0, 11.0])
def test_estimate_frequency_accuracy(wavelength: float) -> None:
    img = _synthetic_ridge_image(np.pi / 3, wavelength=wavelength)
    norm = normalize_image(img)
    ori, _ = estimate_orientation(norm)
    roi = np.ones(img.shape, dtype=np.uint8)
    freq, diag = estimate_frequency(norm, ori, roi, FrequencyConfig())
    assert diag["valid_block_ratio"] > 0.9
    assert abs(diag["median_wavelength_px"] - wavelength) <= 1.0
    assert freq.shape == img.shape


def test_enhance_gabor_matches_spatial_convolution_and_masks_roi() -> None:
    rng = np.random.default_rng(7)
    img = rng.normal(0, 1, (64, 64)).astype(np.float32)
    theta = np.pi / 4
    freq_val = 0.11
    roi = np.ones((64, 64), dtype=np.uint8)
    roi[:8, :] = 0

    img_masked = np.where(roi > 0, img - float(np.mean(img[roi > 0])), 0.0).astype(np.float32)
    ref = ndimage.convolve(img_masked, build_gabor_kernel(theta, freq_val), mode="nearest")
    enh, diag = enhance_gabor(
        img,
        np.full_like(img, theta),
        np.full_like(img, freq_val),
        roi,
    )
    assert diag["num_filters_applied"] == 1
    assert np.all(enh[:8, :] == 0.0)
    corr = float(np.corrcoef(ref[roi > 0], enh[roi > 0])[0, 1])
    assert corr > 0.99999
    u8 = enhanced_to_uint8(enh, roi)
    assert u8.dtype == np.uint8
    assert np.all(u8[:8, :] == 0)


def test_binarize_image_methods_and_validation() -> None:
    enh = _synthetic_ridge_image(0.0).astype(np.float32) - 128.0
    roi = np.ones(enh.shape, dtype=np.uint8)
    b_gabor = binarize_image(enh, roi, BinarizationConfig(method="gabor_zero"))
    b_adapt = binarize_image(enh, roi, BinarizationConfig(method="adaptive_mean"))
    assert set(np.unique(b_gabor)).issubset({0, 1})
    assert set(np.unique(b_adapt)).issubset({0, 1})
    assert 0.35 < float(np.mean(b_gabor)) < 0.65
    with pytest.raises(ValueError, match="Unsupported binarization method"):
        binarize_image(enh, roi, BinarizationConfig(method="invalid"))


def test_thin_zhang_suen_reduces_thick_line() -> None:
    binary = np.zeros((40, 60), dtype=np.uint8)
    binary[16:23, 10:50] = 1  # 7-px thick horizontal bar
    skel, diag = thin_zhang_suen(binary)
    assert diag["converged"] == 1
    assert set(np.unique(skel)).issubset({0, 1})
    assert int(np.sum(skel)) < int(np.sum(binary))
    # Cross-section near center should be exactly 1 pixel wide.
    assert int(np.sum(skel[:, 30])) == 1


def test_pipeline_and_cache_namespace_isolation(tmp_path: Path) -> None:
    img = _synthetic_ridge_image(np.pi / 6, background=255.0)
    pipe = PreprocessingPipeline()
    r1 = pipe.process(img, record_id="DB1_B/101_1.tif", database_name="DB1_B")
    r2 = pipe.process(img, record_id="DB2_B/101_1.tif", database_name="DB2_B")

    assert tuple(r1.stages.keys()) == STAGE_ORDER
    assert r1.total_time_ms > 0.0
    for stage_name in STAGE_ORDER:
        stage = r1.get_stage(stage_name)
        assert stage.image.shape == img.shape
        assert stage.description
        assert stage.algorithm

    p1, _ = save_preprocessing_result(r1, cache_dir=tmp_path)
    p2, _ = save_preprocessing_result(r2, cache_dir=tmp_path)
    assert p1 != p2

    arrays, meta = load_cached_preprocessing("DB1_B/101_1.tif", r1.config.name, cache_dir=tmp_path)
    assert meta["record_id"] == "DB1_B/101_1.tif"
    assert set(arrays.keys()) == set(STAGE_ORDER) | {"orientation_coherence"}
    np.testing.assert_array_equal(arrays["skeleton"], r1.skeleton)


@pytest.mark.skipif(not REAL_DATASET_ROOT.exists(), reason="Real FVC2004 B dataset not present")
@pytest.mark.parametrize(
    ("subdir", "db_name"),
    [("DB1", "DB1_B"), ("DB2", "DB2_B"), ("DB3", "DB3_B")],
)
def test_pipeline_on_real_fvc2004_samples(subdir: str, db_name: str) -> None:
    pipe = PreprocessingPipeline()
    img_path = REAL_DATASET_ROOT / subdir / "101_1.tif"
    res = pipe.process(img_path, record_id=f"{db_name}/101_1.tif", database_name=db_name)

    assert tuple(res.stages.keys()) == STAGE_ORDER
    assert float(np.mean(res.roi_mask > 0)) > 0.05
    assert float(res.stages["frequency"].metadata["valid_block_ratio"]) > 0.5
    assert res.stages["skeleton"].metadata["converged"] == 1
    assert int(np.sum(res.skeleton)) > 1000
    assert np.all(np.isfinite(res.enhanced))
