"""Crossing Number (CN) minutiae extraction and directed orientation estimation."""

from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from src.classical.models import ExtractionConfig, ExtractionResult, Minutia

# Circular clockwise 8-neighborhood offsets (dy, dx): N, NE, E, SE, S, SW, W, NW
_NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def compute_crossing_number_map(skeleton: np.ndarray) -> np.ndarray:
    """Compute vectorized Rutovitz Crossing Number map for foreground skeleton pixels.

    Uses:
        ``CN(P) = 0.5 * sum_{i=1..8} |P_i - P_{i+1}|`` with ``P_9 = P_1``.

    Background pixels receive value ``-1``; foreground pixels receive integer CN
    values (typically ``0`` isolated, ``1`` ending, ``2`` ridge, ``3`` bifurcation,
    ``4`` crossing).
    """
    skel = (skeleton > 0).astype(np.int8)
    padded = np.pad(skel, pad_width=1, mode="constant", constant_values=0)

    ring = [padded[1 + dy : padded.shape[0] - 1 + dy, 1 + dx : padded.shape[1] - 1 + dx] for dy, dx in _NEIGHBORS_8]
    diff_sum = np.zeros_like(skel, dtype=np.int16)
    for i in range(8):
        diff_sum += np.abs(ring[i].astype(np.int16) - ring[(i + 1) % 8].astype(np.int16))

    cn_map = np.full(skel.shape, -1, dtype=np.int8)
    fg = skel == 1
    cn_map[fg] = (diff_sum[fg] // 2).astype(np.int8)
    return cn_map


def _circular_angle_diff(a: float, b: float) -> float:
    """Smallest absolute angular difference in ``[0, pi]`` between two directed angles."""
    diff = abs((a - b) % (2.0 * np.pi))
    return float(min(diff, 2.0 * np.pi - diff))


def _neighbor_coords(skel: np.ndarray, y: int, x: int) -> list[tuple[int, int]]:
    h, w = skel.shape
    out: list[tuple[int, int]] = []
    for dy, dx in _NEIGHBORS_8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
            out.append((ny, nx))
    return out


def _branch_starts(skel: np.ndarray, y: int, x: int) -> list[tuple[int, int]]:
    """Return foreground neighbor starts representing distinct skeleton branches.

    In 8-connected thinned skeletons, a single branch can touch the center pixel
    at two adjacent ring indices; group contiguous foreground runs in the circular
    ring and pick one pixel per run (matching CN transitions).
    """
    h, w = skel.shape
    vals: list[int] = []
    coords: list[tuple[int, int]] = []
    for dy, dx in _NEIGHBORS_8:
        ny, nx = y + dy, x + dx
        inside = 0 <= ny < h and 0 <= nx < w and bool(skel[ny, nx])
        vals.append(1 if inside else 0)
        coords.append((ny, nx))

    starts: list[tuple[int, int]] = []
    for i in range(8):
        if vals[i] == 1 and vals[(i - 1) % 8] == 0:
            starts.append(coords[i])
    return starts


def _trace_branch(
    skel: np.ndarray,
    origin: tuple[int, int],
    first_step: tuple[int, int],
    max_steps: int,
) -> tuple[int, int]:
    """Trace along a skeleton branch from ``origin`` via ``first_step`` up to ``max_steps``."""
    prev = origin
    curr = first_step
    for _ in range(max_steps - 1):
        nbrs = [p for p in _neighbor_coords(skel, curr[0], curr[1]) if p != prev]
        if len(nbrs) != 1:
            break
        prev, curr = curr, nbrs[0]
    return curr


def _estimate_ending_orientation(
    skel: np.ndarray,
    y: int,
    x: int,
    orientation_field: np.ndarray | None,
    cfg: ExtractionConfig,
) -> float:
    starts = _branch_starts(skel, y, x)
    if starts:
        end_y, end_x = _trace_branch(skel, (y, x), starts[0], max_steps=cfg.trace_steps)
        if (end_y, end_x) != (y, x):
            return float(np.arctan2(end_y - y, end_x - x) % (2.0 * np.pi))
    if cfg.fallback_to_orientation_field and orientation_field is not None:
        return float(orientation_field[y, x] % (2.0 * np.pi))
    return 0.0


def _estimate_bifurcation_orientation(
    skel: np.ndarray,
    y: int,
    x: int,
    orientation_field: np.ndarray | None,
    cfg: ExtractionConfig,
) -> float:
    starts = _branch_starts(skel, y, x)
    if len(starts) == 3:
        angles: list[float] = []
        for start in starts:
            end_y, end_x = _trace_branch(skel, (y, x), start, max_steps=cfg.trace_steps)
            if (end_y, end_x) != (y, x):
                angles.append(float(np.arctan2(end_y - y, end_x - x) % (2.0 * np.pi)))
        if len(angles) == 3:
            # The two forked branches have the smallest angular separation;
            # the third branch is the stem orientation of the bifurcation.
            pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
            best_stem = min(
                pairs,
                key=lambda t: _circular_angle_diff(angles[t[0]], angles[t[1]]),
            )[2]
            return angles[best_stem]
    if cfg.fallback_to_orientation_field and orientation_field is not None:
        return float(orientation_field[y, x] % (2.0 * np.pi))
    return 0.0


def extract_minutiae_cn(
    skeleton: np.ndarray,
    roi_mask: np.ndarray | None = None,
    orientation_field: np.ndarray | None = None,
    coherence_map: np.ndarray | None = None,
    config: ExtractionConfig | None = None,
) -> ExtractionResult:
    """Extract candidate ridge endings (CN=1) and bifurcations (CN=3) from a skeleton.

    Args:
        skeleton: Binary 1-pixel thinned skeleton (``1`` = ridge, ``0`` = background).
        roi_mask: Optional binary ROI mask (``1`` = foreground) for ROI restriction
            and distance-to-boundary quality scoring.
        orientation_field: Optional axial orientation map ``[0, pi)`` for fallback angles.
        coherence_map: Optional orientation coherence map ``[0, 1]`` for quality scoring.
        config: Extraction configuration parameters.

    Returns:
        ``ExtractionResult`` containing candidate minutiae, full CN histogram, and timing.
    """
    cfg = config or ExtractionConfig()
    t0 = time.perf_counter()

    skel_bool = skeleton > 0
    cn_map = compute_crossing_number_map(skel_bool)

    fg_cns = cn_map[skel_bool]
    unique_cns, counts = np.unique(fg_cns, return_counts=True)
    cn_counts = {int(k): int(v) for k, v in zip(unique_cns, counts)}

    roi_bool = (roi_mask > 0) if roi_mask is not None else np.ones_like(skel_bool, dtype=bool)
    roi_dist = (
        ndimage.distance_transform_edt(roi_bool).astype(np.float32)
        if roi_mask is not None
        else np.full(skel_bool.shape, cfg.roi_dist_quality_scale, dtype=np.float32)
    )

    candidates: list[Minutia] = []
    for target_cn, m_type in ((1, "ending"), (3, "bifurcation")):
        ys, xs = np.nonzero((cn_map == target_cn) & roi_bool)
        for y_val, x_val in zip(ys.tolist(), xs.tolist()):
            if m_type == "ending":
                angle = _estimate_ending_orientation(skel_bool, y_val, x_val, orientation_field, cfg)
            else:
                angle = _estimate_bifurcation_orientation(
                    skel_bool, y_val, x_val, orientation_field, cfg
                )
            coh = float(coherence_map[y_val, x_val]) if coherence_map is not None else 1.0
            dist_score = min(1.0, float(roi_dist[y_val, x_val]) / max(cfg.roi_dist_quality_scale, 1e-6))
            quality = float(np.clip(0.5 * coh + 0.5 * dist_score, 0.0, 1.0))
            candidates.append(
                Minutia(
                    x=float(x_val),
                    y=float(y_val),
                    minutiae_type=m_type,
                    orientation=angle,
                    quality=quality,
                )
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ExtractionResult(candidates=candidates, cn_counts=cn_counts, elapsed_ms=elapsed_ms)
