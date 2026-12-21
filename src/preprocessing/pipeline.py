"""Shared 8-stage fingerprint preprocessing pipeline and NPZ caching helpers."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.preprocessing.config import PreprocessingConfig
from src.preprocessing.enhancement import (
    binarize_image,
    enhance_gabor,
    thin_zhang_suen,
)
from src.preprocessing.models import STAGE_ORDER, PreprocessingResult, StageOutput
from src.preprocessing.normalization import load_grayscale, normalize_image, segment_roi
from src.preprocessing.ridge_features import estimate_frequency, estimate_orientation
from src.storage import composite_id_to_path, load_json, load_npz, save_json, save_npz


class PreprocessingPipeline:
    """Modular, configurable 8-stage preprocessing shared by all recognition engines.

    Stages executed in order:
        1. ``grayscale``: Image loading and 8-bit grayscale conversion.
        2. ``normalized``: Hong-Wan-Jain mean/variance normalization.
        3. ``roi_mask``: Local-variance ROI segmentation.
        4. ``orientation``: Squared-gradient ridge orientation & coherence estimation.
        5. ``frequency``: Oriented x-signature ridge frequency estimation.
        6. ``enhanced``: FFT-backed oriented Gabor filter bank enhancement.
        7. ``binary``: Ridge/valley binarization inside ROI.
        8. ``skeleton``: Zhang-Suen parallel thinning to 1-pixel ridges.
    """

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def process(
        self,
        image_source: Path | str | np.ndarray,
        record_id: str = "unknown/image",
        database_name: str = "unknown",
    ) -> PreprocessingResult:
        """Run all 8 preprocessing stages and retain every intermediate output."""
        cfg = self.config
        t_total = time.perf_counter()
        stages: dict[str, StageOutput] = {}

        # Stage 1: Grayscale loading
        t0 = time.perf_counter()
        grayscale = load_grayscale(image_source)
        t1 = time.perf_counter()
        stages["grayscale"] = StageOutput(
            name="grayscale",
            title="1. Grayscale Loading",
            algorithm="Pillow L-mode conversion",
            description="Loads the raw fingerprint image and converts it to 8-bit single-channel grayscale without modifying the source file.",
            image=grayscale,
            parameters={"dtype": str(grayscale.dtype)},
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata={
                "height": int(grayscale.shape[0]),
                "width": int(grayscale.shape[1]),
                "mean": round(float(np.mean(grayscale)), 2),
                "std": round(float(np.std(grayscale)), 2),
                "min": int(np.min(grayscale)),
                "max": int(np.max(grayscale)),
            },
        )

        # Stage 2: Normalization
        t0 = time.perf_counter()
        normalized = normalize_image(grayscale, cfg.normalization)
        t1 = time.perf_counter()
        stages["normalized"] = StageOutput(
            name="normalized",
            title="2. Intensity Normalization",
            algorithm="Hong-Wan-Jain Mean/Variance Normalization",
            description="Standardizes global mean and variance to reduce sensor-level illumination and contrast differences.",
            image=normalized,
            parameters=asdict(cfg.normalization),
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata={
                "mean": round(float(np.mean(normalized)), 3),
                "std": round(float(np.std(normalized)), 3),
                "min": round(float(np.min(normalized)), 2),
                "max": round(float(np.max(normalized)), 2),
            },
        )

        # Stage 3: ROI Segmentation
        t0 = time.perf_counter()
        roi_mask, std_map = segment_roi(normalized, cfg.roi)
        t1 = time.perf_counter()
        roi_coverage = float(np.mean(roi_mask > 0))
        stages["roi_mask"] = StageOutput(
            name="roi_mask",
            title="3. ROI Segmentation",
            algorithm="Block Std Threshold + Morphological Cleanup",
            description="Separates foreground fingerprint ridge area from uniform background regardless of background polarity.",
            image=roi_mask,
            parameters=asdict(cfg.roi),
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata={
                "roi_coverage_pct": round(roi_coverage * 100.0, 2),
                "roi_pixels": int(np.sum(roi_mask > 0)),
                "block_std_max": round(float(np.max(std_map)), 2),
            },
        )

        # Stage 4: Orientation Field Estimation
        t0 = time.perf_counter()
        orientation, coherence = estimate_orientation(normalized, cfg.orientation)
        t1 = time.perf_counter()
        roi_bool = roi_mask > 0
        mean_coh = float(np.mean(coherence[roi_bool])) if np.any(roi_bool) else 0.0
        stages["orientation"] = StageOutput(
            name="orientation",
            title="4. Ridge Orientation Field",
            algorithm="Squared-Gradient Double-Angle Averaging (Rao / HWJ)",
            description="Estimates local ridge tangent angle in [0, pi) and coherence reliability in [0, 1].",
            image=orientation,
            parameters=asdict(cfg.orientation),
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata={
                "mean_coherence_in_roi": round(mean_coh, 4),
                "angle_range_rad": [0.0, round(float(np.pi), 4)],
            },
        )

        # Stage 5: Ridge Frequency Estimation
        t0 = time.perf_counter()
        frequency, freq_diag = estimate_frequency(normalized, orientation, roi_mask, cfg.frequency)
        t1 = time.perf_counter()
        stages["frequency"] = StageOutput(
            name="frequency",
            title="5. Ridge Frequency Map",
            algorithm="Oriented X-Signature Peak Spacing (HWJ)",
            description="Projects image patches along local ridge orientation to measure inter-ridge wavelength and spatial frequency (cycles/px).",
            image=frequency,
            parameters=asdict(cfg.frequency),
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata=freq_diag,
        )

        # Stage 6: Gabor Enhancement
        t0 = time.perf_counter()
        enhanced, enh_diag = enhance_gabor(normalized, orientation, frequency, roi_mask, cfg.enhancement)
        t1 = time.perf_counter()
        stages["enhanced"] = StageOutput(
            name="enhanced",
            title="6. Gabor Enhancement",
            algorithm="Quantized Oriented Gabor Filter Bank (FFT)",
            description="Enhances ridge-valley contrast along the estimated local orientation and frequency while suppressing noise.",
            image=enhanced,
            parameters=asdict(cfg.enhancement),
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata={
                **enh_diag,
                "roi_mean": round(float(np.mean(enhanced[roi_bool])), 4) if np.any(roi_bool) else 0.0,
                "roi_std": round(float(np.std(enhanced[roi_bool])), 4) if np.any(roi_bool) else 0.0,
            },
        )

        # Stage 7: Binarization
        t0 = time.perf_counter()
        binary = binarize_image(enhanced, roi_mask, cfg.binarization)
        t1 = time.perf_counter()
        ridge_ratio = float(np.mean(binary[roi_bool] > 0)) if np.any(roi_bool) else 0.0
        stages["binary"] = StageOutput(
            name="binary",
            title="7. Binarization",
            algorithm=f"Thresholding ({cfg.binarization.method})",
            description="Converts enhanced ridges into a binary map (1 = ridge, 0 = valley/background) inside the ROI.",
            image=binary,
            parameters=asdict(cfg.binarization),
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata={
                "ridge_pixels": int(np.sum(binary > 0)),
                "ridge_ratio_in_roi_pct": round(ridge_ratio * 100.0, 2),
            },
        )

        # Stage 8: Thinning / Skeletonization
        t0 = time.perf_counter()
        skeleton, thin_diag = thin_zhang_suen(binary, cfg.thinning)
        t1 = time.perf_counter()
        stages["skeleton"] = StageOutput(
            name="skeleton",
            title="8. Thinning / Skeletonization",
            algorithm="Zhang-Suen Parallel Thinning (1984)",
            description="Reduces binary ridges to 1-pixel-wide 8-connected skeletons for Crossing Number minutiae extraction.",
            image=skeleton,
            parameters=asdict(cfg.thinning),
            elapsed_ms=(t1 - t0) * 1000.0,
            metadata=thin_diag,
        )

        total_time_ms = (time.perf_counter() - t_total) * 1000.0
        return PreprocessingResult(
            record_id=record_id,
            database_name=database_name,
            image_shape=(int(grayscale.shape[0]), int(grayscale.shape[1])),
            config=cfg,
            grayscale=grayscale,
            normalized=normalized,
            roi_mask=roi_mask,
            orientation=orientation,
            orientation_coherence=coherence,
            frequency=frequency,
            enhanced=enhanced,
            binary=binary,
            skeleton=skeleton,
            stages=stages,
            total_time_ms=total_time_ms,
        )


def save_preprocessing_result(
    result: PreprocessingResult,
    cache_dir: Path | str = "data/processed",
) -> tuple[Path, Path]:
    """Persist intermediate arrays (NPZ) and metadata (JSON) keyed by composite ID."""
    root = Path(cache_dir) / result.config.name
    npz_path = composite_id_to_path(root, result.record_id, suffix=".npz")
    json_path = composite_id_to_path(root, result.record_id, suffix=".json")
    save_npz(result.to_arrays_dict(), npz_path, compressed=True)
    save_json(result.summary_metadata(), json_path)
    return npz_path, json_path


def load_cached_preprocessing(
    record_id: str,
    config_name: str = "default_hwj_v1",
    cache_dir: Path | str = "data/processed",
) -> tuple[dict[str, np.ndarray], dict]:
    """Load cached preprocessing arrays and metadata JSON for a composite ID."""
    root = Path(cache_dir) / config_name
    npz_path = composite_id_to_path(root, record_id, suffix=".npz")
    json_path = composite_id_to_path(root, record_id, suffix=".json")
    return load_npz(npz_path), load_json(json_path)


def save_config(config: PreprocessingConfig, path: Path | str) -> Path:
    """Save a ``PreprocessingConfig`` to JSON."""
    return save_json(config.to_dict(), path)


def load_config(path: Path | str) -> PreprocessingConfig:
    """Load a ``PreprocessingConfig`` from JSON."""
    return PreprocessingConfig.from_dict(load_json(path))


__all__ = [
    "STAGE_ORDER",
    "PreprocessingConfig",
    "PreprocessingPipeline",
    "PreprocessingResult",
    "load_cached_preprocessing",
    "load_config",
    "save_config",
    "save_preprocessing_result",
]
