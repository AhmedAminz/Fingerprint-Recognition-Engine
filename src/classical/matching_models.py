"""Data models and configuration for classical minutiae matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RigidTransform:
    """2-D rigid transformation mapping probe coordinates into gallery frame.

    Transformation applied to a probe point ``(x, y)`` with orientation ``theta``:
        ``x' = cos(rot) * x - sin(rot) * y + tx``
        ``y' = sin(rot) * x + cos(rot) * y + ty``
        ``theta' = (theta + rot) mod 2*pi``
    """

    rotation_rad: float
    tx: float
    ty: float

    @property
    def rotation_deg(self) -> float:
        return float(np.degrees(self.rotation_rad))

    def apply_points(self, points: np.ndarray) -> np.ndarray:
        """Transform ``(N, 2)`` ``[x, y]`` points from probe to gallery frame."""
        if len(points) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        c = float(np.cos(self.rotation_rad))
        s = float(np.sin(self.rotation_rad))
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        return (points.astype(np.float32) @ rot.T) + np.array([self.tx, self.ty], dtype=np.float32)

    def apply_orientations(self, angles: np.ndarray) -> np.ndarray:
        """Rotate directed orientations in radians modulo ``2*pi``."""
        return ((angles.astype(np.float32) + self.rotation_rad) % (2.0 * np.pi)).astype(np.float32)

    def to_dict(self) -> dict[str, float]:
        return {
            "rotation_rad": round(float(self.rotation_rad), 6),
            "rotation_deg": round(self.rotation_deg, 3),
            "tx": round(float(self.tx), 3),
            "ty": round(float(self.ty), 3),
        }


@dataclass(frozen=True)
class MatcherConfig:
    """Configuration shared across classical minutiae matching algorithms."""

    dist_tol: float = 15.0
    angle_tol_deg: float = 20.0
    max_rotation_deg: float = 45.0
    require_same_type: bool = False
    type_mismatch_weight: float = 0.7
    score_mode: str = "geom_mean"  # "geom_mean", "dice", or "min_norm"
    # Hough-voting parameters
    hough_angle_bin_deg: float = 6.0
    hough_trans_bin_px: float = 12.0
    hough_top_k: int = 16
    refine_iterations: int = 3
    # Edge-seeded RANSAC parameters
    ransac_max_iterations: int = 250
    ransac_edge_len_min: float = 18.0
    ransac_edge_len_max: float = 160.0
    ransac_edge_len_tol: float = 10.0
    ransac_edge_angle_tol_deg: float = 18.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatchPair:
    """Single matched correspondence between a probe and gallery minutia."""

    probe_idx: int
    gallery_idx: int
    spatial_dist: float
    angle_diff_deg: float
    same_type: bool


@dataclass(frozen=True)
class MatchResult:
    """Structured result returned by every classical minutiae matcher.

    Note:
        ``similarity_score`` is an uncalibrated geometric similarity value in
        ``[0, 1]`` and must NOT be interpreted as a probability.
    """

    matcher_name: str
    probe_id: str
    gallery_id: str
    similarity_score: float
    num_matched: int
    probe_count: int
    gallery_count: int
    transform: RigidTransform | None
    matched_pairs: tuple[MatchPair, ...]
    elapsed_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize core numeric fields (excluding raw pair list) for tables/JSON."""
        return {
            "matcher_name": self.matcher_name,
            "probe_id": self.probe_id,
            "gallery_id": self.gallery_id,
            "similarity_score": round(float(self.similarity_score), 6),
            "num_matched": int(self.num_matched),
            "probe_count": int(self.probe_count),
            "gallery_count": int(self.gallery_count),
            "transform": self.transform.to_dict() if self.transform is not None else None,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "metadata": self.metadata,
        }
