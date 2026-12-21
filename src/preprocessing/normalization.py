"""Stages 1-3: Grayscale loading, intensity normalization, and ROI segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from src.preprocessing.config import NormalizationConfig, ROISegmentationConfig


def load_grayscale(image_source: Path | str | np.ndarray) -> np.ndarray:
    """Load an image path or array and convert it to 2-D ``uint8`` grayscale.

    Args:
        image_source: Filesystem path to an image file, or an existing 2-D / 3-D
            NumPy array.

    Returns:
        2-D ``np.ndarray`` of dtype ``uint8`` with shape ``(H, W)``.
    """
    if isinstance(image_source, (str, Path)):
        with Image.open(image_source) as img:
            gray = img.convert("L")
            return np.asarray(gray, dtype=np.uint8)

    if isinstance(image_source, np.ndarray):
        if image_source.ndim == 2:
            arr = image_source
        elif image_source.ndim == 3 and image_source.shape[2] in {3, 4}:
            rgb = image_source[..., :3].astype(np.float32)
            arr = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        else:
            raise ValueError(
                f"Expected 2-D grayscale or 3-D RGB/RGBA array, got shape {image_source.shape}."
            )
        return np.clip(arr, 0, 255).astype(np.uint8)

    raise TypeError(f"Unsupported image source type: {type(image_source).__name__}")


def normalize_image(
    grayscale: np.ndarray,
    config: NormalizationConfig | None = None,
) -> np.ndarray:
    """Apply Hong-Wan-Jain (1998) mean and variance normalization.

    Maps image intensities to target mean ``m0`` and variance ``v0`` while
    preserving ridge/valley contrast structure:
        ``N(i, j) = m0 + sign(I - m) * sqrt(v0 * (I - m)^2 / v)``

    Returns:
        2-D ``np.ndarray`` of dtype ``float32``.
    """
    cfg = config or NormalizationConfig()
    img = grayscale.astype(np.float32)
    mean = float(np.mean(img))
    var = float(np.var(img))
    if var < cfg.eps:
        return np.full_like(img, cfg.target_mean, dtype=np.float32)

    scale = np.sqrt(cfg.target_variance / var)
    return (cfg.target_mean + (img - mean) * scale).astype(np.float32)


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, num_features = ndimage.label(mask)
    if num_features <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # exclude background label
    largest = int(np.argmax(counts))
    return labeled == largest


def segment_roi(
    normalized: np.ndarray,
    config: ROISegmentationConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment foreground fingerprint region using local block standard deviation.

    Local variance is invariant to background polarity, handling bright-background
    (DB1_B), fixed-border (DB2_B), and dark-background (DB3_B) images uniformly.

    Returns:
        Tuple of ``(roi_mask, std_map)`` where ``roi_mask`` is ``uint8`` in ``{0, 1}``
        and ``std_map`` is a pixel-resolution ``float32`` local standard deviation map.
    """
    cfg = config or ROISegmentationConfig()
    h, w = normalized.shape
    bs = cfg.block_size
    if bs < 2:
        raise ValueError(f"block_size must be >= 2, got {bs}")

    # Compute local standard deviation per non-overlapping block.
    n_rows = int(np.ceil(h / bs))
    n_cols = int(np.ceil(w / bs))
    block_std = np.zeros((n_rows, n_cols), dtype=np.float32)
    std_map = np.zeros((h, w), dtype=np.float32)

    for r in range(n_rows):
        y0 = r * bs
        y1 = min(y0 + bs, h)
        for c in range(n_cols):
            x0 = c * bs
            x1 = min(x0 + bs, w)
            patch = normalized[y0:y1, x0:x1]
            s = float(np.std(patch))
            block_std[r, c] = s
            std_map[y0:y1, x0:x1] = s

    # Robust threshold: relative to 90th percentile of block stds, with a floor.
    ref_std = float(np.percentile(block_std, 90))
    threshold = max(cfg.min_std_threshold, cfg.std_threshold_ratio * ref_std)
    block_mask = block_std > threshold

    if cfg.morph_closing_size > 0:
        struct = np.ones((cfg.morph_closing_size, cfg.morph_closing_size), dtype=bool)
        block_mask = ndimage.binary_closing(block_mask, structure=struct)
    if cfg.fill_holes:
        block_mask = ndimage.binary_fill_holes(block_mask)
    if cfg.keep_largest_component:
        block_mask = _keep_largest_component(block_mask)
    if cfg.erode_iterations > 0 and np.any(block_mask):
        eroded = ndimage.binary_erosion(block_mask, iterations=cfg.erode_iterations)
        # Avoid wiping out tiny synthetic/low-area masks completely.
        if np.any(eroded):
            block_mask = eroded

    # Expand block mask back to full pixel resolution.
    mask = np.zeros((h, w), dtype=bool)
    for r in range(n_rows):
        y0 = r * bs
        y1 = min(y0 + bs, h)
        for c in range(n_cols):
            x0 = c * bs
            x1 = min(x0 + bs, w)
            if block_mask[r, c]:
                mask[y0:y1, x0:x1] = True

    if cfg.border_margin > 0:
        m = cfg.border_margin
        if 2 * m < h and 2 * m < w:
            mask[:m, :] = False
            mask[-m:, :] = False
            mask[:, :m] = False
            mask[:, -m:] = False

    return mask.astype(np.uint8), std_map
