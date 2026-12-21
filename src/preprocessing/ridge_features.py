"""Stages 4-5: Ridge orientation field and ridge frequency map estimation."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from src.preprocessing.config import FrequencyConfig, OrientationConfig


def estimate_orientation(
    normalized: np.ndarray,
    config: OrientationConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local ridge orientation and coherence via squared-gradient averaging.

    Uses the Rao / Hong-Wan-Jain (1998) double-angle formulation in standard
    image coordinates (``x`` right, ``y`` down). Returned angles lie in
    ``[0, pi)`` and point **along the ridge tangent**:
    - Horizontal ridge: ``0``
    - Vertical ridge: ``pi / 2``
    - Down-right diagonal ridge (``y = x``): ``pi / 4``

    Returns:
        Tuple of ``(orientation, coherence)``, both ``float32`` arrays of shape
        ``(H, W)`` with ``orientation`` in ``[0, pi)`` and ``coherence`` in ``[0, 1]``.
    """
    cfg = config or OrientationConfig()
    img = normalized.astype(np.float32)

    if cfg.gradient_sigma > 0:
        img = ndimage.gaussian_filter(img, sigma=cfg.gradient_sigma)

    gx = ndimage.sobel(img, axis=1, mode="nearest")
    gy = ndimage.sobel(img, axis=0, mode="nearest")

    # Double-angle gradient vectors before smoothing to avoid pi-wrap cancellation.
    vx = 2.0 * gx * gy
    vy = gx * gx - gy * gy
    energy = gx * gx + gy * gy

    window_sigma = max(1.0, cfg.block_size * cfg.smooth_sigma * 0.5)
    vx_s = ndimage.gaussian_filter(vx, sigma=window_sigma, mode="nearest")
    vy_s = ndimage.gaussian_filter(vy, sigma=window_sigma, mode="nearest")
    e_s = ndimage.gaussian_filter(energy, sigma=window_sigma, mode="nearest")

    # Ridge tangent is orthogonal to gradient direction.
    theta = (0.5 * np.arctan2(vx_s, vy_s) + 0.5 * np.pi) % np.pi
    mag = np.sqrt(vx_s * vx_s + vy_s * vy_s)
    coherence = np.clip(mag / (e_s + cfg.eps), 0.0, 1.0)

    return theta.astype(np.float32), coherence.astype(np.float32)


def _block_circular_mean_orientation(theta_block: np.ndarray) -> float:
    """Compute circular mean of axial ridge angles in ``[0, pi)``."""
    double_angles = 2.0 * theta_block
    sin_mean = float(np.mean(np.sin(double_angles)))
    cos_mean = float(np.mean(np.cos(double_angles)))
    return float((0.5 * np.arctan2(sin_mean, cos_mean)) % np.pi)


def _estimate_block_frequency(
    patch: np.ndarray,
    theta: float,
    cfg: FrequencyConfig,
) -> float | None:
    """Estimate ridge frequency (cycles/pixel) for a single patch via x-signature."""
    # Rotate patch so ridges become vertical (theta -> pi/2).
    # In scipy.ndimage.rotate, positive angles rotate counter-clockwise in (x, y)
    # when y points down — equivalent to increasing clockwise angle visually.
    # For a ridge at angle theta (measured CW from +x in y-down coords), rotating
    # by (theta - pi/2) degrees CW brings it to vertical.
    angle_deg = float(np.degrees(theta - 0.5 * np.pi))
    rotated = ndimage.rotate(patch, angle=angle_deg, reshape=False, order=1, mode="nearest")

    h, w = rotated.shape
    cy, cx = h // 2, w // 2
    half_h = min(cfg.window_width // 2, cy)
    half_w = min(cfg.block_size // 2, cx)
    crop = rotated[cy - half_h : cy + half_h + 1, cx - half_w : cx + half_w + 1]
    if crop.size == 0:
        return None

    # Average along vertical (ridge) axis to obtain 1-D x-signature.
    x_sig = np.mean(crop, axis=0)
    sig_range = float(np.max(x_sig) - np.min(x_sig))
    if sig_range < 1e-3:
        return None

    # Ridge peaks and valleys both share the same period; count peaks of inverted
    # or raw waveform with prominence threshold.
    prominence = cfg.min_peak_prominence_ratio * sig_range
    peaks, _ = signal.find_peaks(
        x_sig,
        distance=max(2.0, cfg.min_wavelength * 0.8),
        prominence=prominence,
    )
    if len(peaks) < 2:
        # Try inverted polarity in case peaks are sharper on valleys.
        peaks, _ = signal.find_peaks(
            -x_sig,
            distance=max(2.0, cfg.min_wavelength * 0.8),
            prominence=prominence,
        )
    if len(peaks) < 2:
        return None

    wavelength = float(np.median(np.diff(peaks)))
    if cfg.min_wavelength <= wavelength <= cfg.max_wavelength:
        return 1.0 / wavelength
    return None


def estimate_frequency(
    normalized: np.ndarray,
    orientation: np.ndarray,
    roi_mask: np.ndarray,
    config: FrequencyConfig | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Estimate local ridge frequency map (cycles/pixel) using oriented x-signatures.

    Invalid ROI blocks fall back to the median of valid ROI block frequencies
    (or ``config.fallback_frequency`` if no valid blocks exist).

    Returns:
        Tuple of ``(frequency_map, diagnostics)`` where ``frequency_map`` is a
        ``float32`` array of shape ``(H, W)`` (0 outside ROI).
    """
    cfg = config or FrequencyConfig()
    h, w = normalized.shape
    bs = cfg.block_size
    half = bs // 2
    pad = half
    padded = np.pad(normalized.astype(np.float32), pad_width=pad, mode="edge")

    n_rows = int(np.ceil(h / bs))
    n_cols = int(np.ceil(w / bs))
    block_freq = np.zeros((n_rows, n_cols), dtype=np.float32)
    roi_blocks = np.zeros((n_rows, n_cols), dtype=bool)
    valid_freqs: list[float] = []

    for r in range(n_rows):
        y0 = r * bs
        y1 = min(y0 + bs, h)
        cy = (y0 + y1) // 2
        for c in range(n_cols):
            x0 = c * bs
            x1 = min(x0 + bs, w)
            if not np.any(roi_mask[y0:y1, x0:x1]):
                continue
            roi_blocks[r, c] = True
            cx = (x0 + x1) // 2
            theta_b = _block_circular_mean_orientation(orientation[y0:y1, x0:x1])
            patch = padded[cy : cy + 2 * half + 1, cx : cx + 2 * half + 1]
            freq = _estimate_block_frequency(patch, theta_b, cfg)
            if freq is not None:
                block_freq[r, c] = freq
                valid_freqs.append(freq)

    median_freq = float(np.median(valid_freqs)) if valid_freqs else cfg.fallback_frequency
    total_roi_blocks = int(np.sum(roi_blocks))
    valid_count = len(valid_freqs)

    # Fill missing ROI blocks with median frequency and smooth gently.
    filled = block_freq.copy()
    missing_roi = roi_blocks & (filled <= 0)
    filled[missing_roi] = median_freq
    if valid_count > 0:
        # Normalized convolution over ROI blocks so zeros outside ROI do not bias values.
        weights = ndimage.gaussian_filter(roi_blocks.astype(np.float32), sigma=0.8)
        numer = ndimage.gaussian_filter(filled * roi_blocks.astype(np.float32), sigma=0.8)
        with np.errstate(divide="ignore", invalid="ignore"):
            smoothed = np.where(weights > 1e-6, numer / weights, median_freq)
        filled[roi_blocks] = smoothed[roi_blocks]

    freq_map = np.zeros((h, w), dtype=np.float32)
    for r in range(n_rows):
        y0 = r * bs
        y1 = min(y0 + bs, h)
        for c in range(n_cols):
            x0 = c * bs
            x1 = min(x0 + bs, w)
            if roi_blocks[r, c]:
                freq_map[y0:y1, x0:x1] = filled[r, c]

    freq_map *= (roi_mask > 0).astype(np.float32)
    diagnostics = {
        "valid_block_ratio": round(valid_count / max(total_roi_blocks, 1), 4),
        "valid_blocks": valid_count,
        "roi_blocks": total_roi_blocks,
        "median_frequency": round(median_freq, 5),
        "median_wavelength_px": round(1.0 / median_freq, 2) if median_freq > 0 else 0.0,
    }
    return freq_map, diagnostics
