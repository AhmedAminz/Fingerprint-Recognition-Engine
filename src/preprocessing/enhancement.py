"""Stages 6-8: Oriented Gabor enhancement, binarization, and Zhang-Suen thinning."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from src.preprocessing.config import (
    BinarizationConfig,
    GaborEnhancementConfig,
    ThinningConfig,
)


def build_gabor_kernel(
    theta: float,
    frequency: float,
    config: GaborEnhancementConfig | None = None,
) -> np.ndarray:
    """Create a zero-mean even-symmetric 2-D Gabor kernel aligned with ridge tangent ``theta``.

    Matches the coordinate convention of :func:`estimate_orientation`:
    ``theta = 0`` aligns with horizontal ridges, ``pi/2`` with vertical ridges,
    and ``pi/4`` with down-right diagonal ridges (``y = x``).
    """
    cfg = config or GaborEnhancementConfig()
    size = cfg.kernel_size
    if size % 2 == 0:
        size += 1
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)

    # x_rot runs perpendicular to the ridge tangent; y_rot runs along the ridge.
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x_rot = -x * sin_t + y * cos_t
    y_rot = x * cos_t + y * sin_t

    sigma_x = max(1.0, cfg.sigma_x_factor / frequency)
    sigma_y = max(1.0, cfg.sigma_y_factor / frequency)
    envelope = np.exp(-0.5 * ((x_rot**2) / (sigma_x**2) + (y_rot**2) / (sigma_y**2)))
    kernel = envelope * np.cos(2.0 * np.pi * frequency * x_rot)
    kernel -= np.mean(kernel)
    norm = float(np.sqrt(np.sum(kernel**2)))
    if norm > 1e-8:
        kernel /= norm
    return kernel.astype(np.float32)


def enhance_gabor(
    normalized: np.ndarray,
    orientation: np.ndarray,
    frequency: np.ndarray,
    roi_mask: np.ndarray,
    config: GaborEnhancementConfig | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Enhance fingerprint ridges using a quantized oriented Gabor filter bank.

    Returns:
        Tuple of ``(enhanced, diagnostics)`` where ``enhanced`` is a zero-centered
        ``float32`` image (dark ridges negative, bright valleys positive, ``0``
        outside ``roi_mask``).
    """
    cfg = config or GaborEnhancementConfig()
    roi = roi_mask > 0
    if not np.any(roi):
        return np.zeros_like(normalized, dtype=np.float32), {"num_filters_applied": 0}

    # Zero-center image inside ROI so DC bias never leaks across mask boundaries.
    img = normalized.astype(np.float32)
    roi_mean = float(np.mean(img[roi]))
    img_centered = np.where(roi, img - roi_mean, 0.0).astype(np.float32)

    # Quantize orientation into uniform bins in [0, pi).
    n_ori = cfg.num_orientations
    ori_step = np.pi / n_ori
    ori_idx = (np.floor(((orientation % np.pi) + 0.5 * ori_step) / ori_step).astype(np.int32)) % n_ori

    # Quantize valid frequencies inside ROI.
    freq_clipped = np.clip(frequency, cfg.min_frequency, cfg.max_frequency)
    q = max(cfg.frequency_quantization, 1e-4)
    freq_idx = np.round(freq_clipped / q).astype(np.int32)

    # Precompute the padded 2-D FFT of the centered image once for fast bank filtering.
    h, w = img_centered.shape
    ksize = cfg.kernel_size if cfg.kernel_size % 2 == 1 else cfg.kernel_size + 1
    half = ksize // 2
    fft_h = int(2 ** np.ceil(np.log2(h + ksize - 1)))
    fft_w = int(2 ** np.ceil(np.log2(w + ksize - 1)))
    padded_img = np.pad(img_centered, pad_width=half, mode="edge")
    img_fft = np.fft.rfft2(padded_img, s=(fft_h, fft_w))

    enhanced = np.zeros_like(img, dtype=np.float32)
    filters_applied = 0

    for f_bin in np.unique(freq_idx[roi]):
        f_val = float(np.clip(f_bin * q, cfg.min_frequency, cfg.max_frequency))
        f_mask = roi & (freq_idx == f_bin)
        for o_bin in np.unique(ori_idx[f_mask]):
            select = f_mask & (ori_idx == o_bin)
            if not np.any(select):
                continue
            theta = float(o_bin) * ori_step
            kernel = build_gabor_kernel(theta=theta, frequency=f_val, config=cfg)
            kernel_fft = np.fft.rfft2(kernel[::-1, ::-1], s=(fft_h, fft_w))
            conv = np.fft.irfft2(img_fft * kernel_fft, s=(fft_h, fft_w))
            response = conv[ksize - 1 : ksize - 1 + h, ksize - 1 : ksize - 1 + w]
            enhanced[select] = response[select]
            filters_applied += 1

    # Standardize enhanced contrast inside ROI for stable visualization/binarization.
    roi_vals = enhanced[roi]
    std = float(np.std(roi_vals))
    if std > 1e-6:
        enhanced = np.where(roi, enhanced / std, 0.0).astype(np.float32)

    return enhanced, {
        "num_filters_applied": int(filters_applied),
        "unique_frequencies": int(len(np.unique(freq_idx[roi]))),
    }


def _remove_small_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return binary
    labeled, num_features = ndimage.label(binary)
    if num_features == 0:
        return binary
    counts = np.bincount(labeled.ravel())
    keep = counts >= min_area
    keep[0] = False
    return keep[labeled]


def binarize_image(
    enhanced: np.ndarray,
    roi_mask: np.ndarray,
    config: BinarizationConfig | None = None,
) -> np.ndarray:
    """Convert enhanced grayscale image to binary ridge map (``1`` = ridge, ``0`` = valley).

    Supports ``"gabor_zero"`` (global threshold on zero-centered Gabor response)
    and ``"adaptive_mean"`` (local mean thresholding).
    """
    cfg = config or BinarizationConfig()
    roi = roi_mask > 0

    if cfg.method == "gabor_zero":
        if cfg.invert_ridges:
            mask = enhanced < cfg.threshold
        else:
            mask = enhanced > cfg.threshold
    elif cfg.method == "adaptive_mean":
        win = max(3, int(cfg.adaptive_window))
        local_mean = ndimage.uniform_filter(enhanced.astype(np.float32), size=win, mode="nearest")
        if cfg.invert_ridges:
            mask = enhanced < (local_mean - cfg.adaptive_offset)
        else:
            mask = enhanced > (local_mean + cfg.adaptive_offset)
    else:
        raise ValueError(
            f"Unsupported binarization method {cfg.method!r}. Expected 'gabor_zero' or 'adaptive_mean'."
        )

    mask &= roi
    if cfg.min_component_area > 1:
        mask = _remove_small_components(mask, cfg.min_component_area)
    return mask.astype(np.uint8)


def thin_zhang_suen(
    binary: np.ndarray,
    config: ThinningConfig | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Thin binary ridges (``1`` = foreground) to 1-pixel width via Zhang-Suen (1984).

    Uses vectorized two-subiteration parallel deletion on a 1-pixel zero-padded
    copy to preserve 8-connectivity and ridge endpoints for Crossing Number extraction.

    Returns:
        Tuple of ``(skeleton, diagnostics)`` where ``skeleton`` is ``uint8`` in ``{0, 1}``.
    """
    cfg = config or ThinningConfig()
    padded = np.pad((binary > 0).astype(np.uint8), pad_width=1, mode="constant", constant_values=0)

    iterations = 0
    for _ in range(cfg.max_iterations):
        changed = False
        for step in (0, 1):
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            p1 = padded[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            cond_base = (p1 == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
            if step == 0:
                cond_step = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond_step = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            to_remove = cond_base & cond_step
            if np.any(to_remove):
                p1[to_remove] = 0
                changed = True

        iterations += 1
        if not changed:
            break

    skeleton = padded[1:-1, 1:-1].astype(np.uint8)
    return skeleton, {
        "iterations": iterations,
        "converged": int(not changed),
        "skeleton_pixels": int(np.sum(skeleton)),
    }


def enhanced_to_uint8(enhanced: np.ndarray, roi_mask: np.ndarray | None = None) -> np.ndarray:
    """Scale a zero-centered float32 enhanced image to ``uint8`` ``[0, 255]`` for display or CNNs."""
    arr = np.clip(enhanced, -3.0, 3.0)
    scaled = ((arr + 3.0) / 6.0 * 255.0).astype(np.uint8)
    if roi_mask is not None:
        scaled = np.where(roi_mask > 0, scaled, 0).astype(np.uint8)
    return scaled
