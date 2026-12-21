"""Multi-rule false-minutiae validation stage.

Targets physical artifacts introduced by image boundaries, ROI edges, isolated
ridge fragments, low-quality regions, crossing points, short spurs, broken
ridges, and adjacent same-type skeleton duplicates—without applying aggressive
blanket distance pruning that removes valid nearby minutiae.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
from scipy import ndimage

from src.classical.minutiae_extraction import compute_crossing_number_map
from src.classical.models import Minutia, ValidationConfig, ValidationResult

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


def _angle_diff_deg(a: float, b: float) -> float:
    diff = abs((a - b) % (2.0 * np.pi))
    return float(np.degrees(min(diff, 2.0 * np.pi - diff)))


def _are_connected_short_path(
    skel: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    max_steps: int,
) -> bool:
    """Return True if ``target`` is reachable from ``start`` along skeleton in <= ``max_steps``."""
    h, w = skel.shape
    visited = {start}
    frontier = [(start[0], start[1], 0)]
    idx = 0
    while idx < len(frontier):
        y, x, dist = frontier[idx]
        idx += 1
        if (y, x) == target:
            return True
        if dist >= max_steps:
            continue
        for dy, dx in _NEIGHBORS_8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] and (ny, nx) not in visited:
                visited.add((ny, nx))
                frontier.append((ny, nx, dist + 1))
    return False


def validate_minutiae(
    candidates: list[Minutia],
    skeleton: np.ndarray,
    roi_mask: np.ndarray,
    coherence_map: np.ndarray | None = None,
    config: ValidationConfig | None = None,
) -> ValidationResult:
    """Filter false minutiae candidates while recording exact rejection reasons.

    Args:
        candidates: Candidate minutiae returned by CN extraction.
        skeleton: Binary 1-pixel thinned skeleton (``1`` = ridge).
        roi_mask: Binary foreground ROI mask (``1`` = foreground).
        coherence_map: Optional orientation coherence map ``[0, 1]``.
        config: Validation rule thresholds.

    Returns:
        ``ValidationResult`` with kept minutiae, rejected ``(minutia, reason)``
        pairs, per-reason counts, and runtime in milliseconds.
    """
    cfg = config or ValidationConfig()
    t0 = time.perf_counter()

    h, w = skeleton.shape
    skel_bool = skeleton > 0
    roi_bool = roi_mask > 0

    roi_dist = ndimage.distance_transform_edt(roi_bool).astype(np.float32)

    # 8-connected components for isolated dot / short fragment removal.
    struct8 = np.ones((3, 3), dtype=np.uint8)
    labeled, _ = ndimage.label(skel_bool, structure=struct8)
    comp_sizes = np.bincount(labeled.ravel())

    crossing_coords = np.zeros((0, 2), dtype=np.float32)
    if cfg.remove_crossing_artifacts:
        cn_map = compute_crossing_number_map(skel_bool)
        cy, cx = np.nonzero(cn_map >= 4)
        if len(cy) > 0:
            crossing_coords = np.column_stack([cx, cy]).astype(np.float32)

    active: list[Minutia] = []
    rejected: list[tuple[Minutia, str]] = []

    # Rule pass 1: Independent pointwise & quality checks.
    for m in candidates:
        x_i = int(round(m.x))
        y_i = int(round(m.y))

        if (
            x_i < cfg.image_border_margin
            or x_i >= w - cfg.image_border_margin
            or y_i < cfg.image_border_margin
            or y_i >= h - cfg.image_border_margin
        ):
            rejected.append((m, "image_border"))
            continue

        if float(roi_dist[y_i, x_i]) < cfg.roi_border_margin:
            rejected.append((m, "roi_border"))
            continue

        label_id = int(labeled[y_i, x_i])
        if label_id == 0 or int(comp_sizes[label_id]) < cfg.min_component_pixels:
            rejected.append((m, "small_component"))
            continue

        if coherence_map is not None and float(coherence_map[y_i, x_i]) < cfg.min_coherence:
            rejected.append((m, "low_coherence"))
            continue

        if len(crossing_coords) > 0:
            dists = np.hypot(crossing_coords[:, 0] - m.x, crossing_coords[:, 1] - m.y)
            if float(np.min(dists)) <= cfg.crossing_artifact_radius:
                rejected.append((m, "crossing_artifact"))
                continue

        active.append(m)

    drop_reasons: dict[int, str] = {}

    # Rule pass 2: Spur detection (ending connected along short skeleton path to bifurcation).
    if cfg.spur_max_dist > 0:
        end_idxs = [i for i, m in enumerate(active) if m.minutiae_type == "ending"]
        bif_idxs = [i for i, m in enumerate(active) if m.minutiae_type == "bifurcation"]
        max_steps = int(np.ceil(cfg.spur_max_dist * 1.6))
        for ei in end_idxs:
            if ei in drop_reasons:
                continue
            em = active[ei]
            for bi in bif_idxs:
                if bi in drop_reasons:
                    continue
                bm = active[bi]
                dist = float(np.hypot(em.x - bm.x, em.y - bm.y))
                if dist <= cfg.spur_max_dist and _are_connected_short_path(
                    skel_bool,
                    (int(round(em.y)), int(round(em.x))),
                    (int(round(bm.y)), int(round(bm.x))),
                    max_steps=max_steps,
                ):
                    drop_reasons[ei] = "spur"
                    drop_reasons[bi] = "spur"
                    break

    # Rule pass 3: Broken ridges (nearby collinear ending pairs pointing opposite ways).
    if cfg.broken_ridge_max_dist > 0:
        end_idxs = [
            i for i, m in enumerate(active) if i not in drop_reasons and m.minutiae_type == "ending"
        ]
        for pos, i in enumerate(end_idxs):
            if i in drop_reasons:
                continue
            m1 = active[i]
            for j in end_idxs[pos + 1 :]:
                if j in drop_reasons:
                    continue
                m2 = active[j]
                dx = m2.x - m1.x
                dy = m2.y - m1.y
                dist = float(np.hypot(dx, dy))
                if dist < 1e-3 or dist > cfg.broken_ridge_max_dist:
                    continue
                # Opposite ridge orientations (ending traces point *into* each ridge).
                if _angle_diff_deg(m1.orientation, m2.orientation + np.pi) > cfg.broken_ridge_angle_tol_deg:
                    continue
                # Ending orientation must be roughly collinear with the gap vector.
                gap_angle_12 = float(np.arctan2(dy, dx) % (2.0 * np.pi))
                gap_angle_21 = float(np.arctan2(-dy, -dx) % (2.0 * np.pi))
                # For a break, each ending traces AWAY from the gap (opposite gap vector).
                c1 = _angle_diff_deg(m1.orientation, gap_angle_12 + np.pi)
                c2 = _angle_diff_deg(m2.orientation, gap_angle_21 + np.pi)
                if c1 <= cfg.broken_ridge_collinear_tol_deg and c2 <= cfg.broken_ridge_collinear_tol_deg:
                    drop_reasons[i] = "broken_ridge"
                    drop_reasons[j] = "broken_ridge"
                    break

    # Rule pass 4: Collapse very close same-type skeleton duplicates (keep higher quality).
    if cfg.min_same_type_dist > 0:
        remaining = [i for i in range(len(active)) if i not in drop_reasons]
        # Process highest quality first so the strongest representative survives.
        remaining.sort(key=lambda idx: active[idx].quality, reverse=True)
        kept_indices: list[int] = []
        for idx in remaining:
            m = active[idx]
            is_dup = False
            for k_idx in kept_indices:
                km = active[k_idx]
                if km.minutiae_type != m.minutiae_type:
                    continue
                if float(np.hypot(m.x - km.x, m.y - km.y)) < cfg.min_same_type_dist:
                    is_dup = True
                    break
            if is_dup:
                drop_reasons[idx] = "same_type_cluster"
            else:
                kept_indices.append(idx)

    validated: list[Minutia] = []
    for idx, m in enumerate(active):
        reason = drop_reasons.get(idx)
        if reason is not None:
            rejected.append((m, reason))
        else:
            validated.append(m)

    counts = dict(sorted(Counter(reason for _, reason in rejected).items()))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ValidationResult(
        validated=validated,
        rejected=rejected,
        rejection_counts=counts,
        elapsed_ms=elapsed_ms,
    )
