"""Data models for minutiae, extraction/validation configs, and templates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

MinutiaType = Literal["ending", "bifurcation"]


@dataclass(frozen=True)
class Minutia:
    """Single fingerprint minutia with consistent project-wide representation.

    Attributes:
        x: Horizontal pixel coordinate (column index).
        y: Vertical pixel coordinate (row index).
        minutiae_type: Either ``"ending"`` (CN=1) or ``"bifurcation"`` (CN=3).
        orientation: Directed ridge angle in radians within ``[0, 2*pi)``.
        quality: Reliability estimate in ``[0, 1]`` combining local coherence
            and distance from the ROI boundary.
    """

    x: float
    y: float
    minutiae_type: MinutiaType
    orientation: float
    quality: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize minutia to a JSON-compatible dictionary."""
        return {
            "x": float(self.x),
            "y": float(self.y),
            "minutiae_type": self.minutiae_type,
            "orientation": round(float(self.orientation), 5),
            "quality": round(float(self.quality), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Minutia:
        """Reconstruct a ``Minutia`` from a dictionary."""
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            minutiae_type=data["minutiae_type"],
            orientation=float(data["orientation"]),
            quality=float(data.get("quality", 1.0)),
        )


@dataclass(frozen=True)
class ExtractionConfig:
    """Parameters for Crossing Number minutiae extraction."""

    trace_steps: int = 8
    fallback_to_orientation_field: bool = True
    roi_dist_quality_scale: float = 20.0


@dataclass(frozen=True)
class ValidationConfig:
    """Parameters for multi-rule false-minutiae validation.

    Filtering targets physical preprocessing artifacts (image/ROI borders,
    isolated dots, short spurs, collinear broken-ridge ending pairs, and
    adjacent skeleton artifacts) without blindly discarding nearby valid pairs.
    """

    image_border_margin: int = 10
    roi_border_margin: float = 10.0
    min_component_pixels: int = 15
    min_coherence: float = 0.15
    spur_max_dist: float = 12.0
    broken_ridge_max_dist: float = 14.0
    broken_ridge_angle_tol_deg: float = 40.0
    broken_ridge_collinear_tol_deg: float = 40.0
    min_same_type_dist: float = 4.0
    remove_crossing_artifacts: bool = True
    crossing_artifact_radius: float = 3.0


@dataclass
class ExtractionResult:
    """Raw output of Crossing Number minutiae extraction prior to validation."""

    candidates: list[Minutia]
    cn_counts: dict[int, int]
    elapsed_ms: float


@dataclass
class ValidationResult:
    """Output of false-minutiae validation retaining rejection diagnostics."""

    validated: list[Minutia]
    rejected: list[tuple[Minutia, str]]
    rejection_counts: dict[str, int]
    elapsed_ms: float

    @property
    def num_candidates(self) -> int:
        return len(self.validated) + len(self.rejected)


@dataclass(frozen=True)
class FingerprintTemplate:
    """Immutable minutiae template preserving full dataset and image provenance."""

    template_id: str
    identity_id: str
    database_name: str
    source_record_id: str
    image_height: int
    image_width: int
    minutiae: tuple[Minutia, ...]
    quality_summary: dict[str, Any] = field(default_factory=dict)

    @property
    def num_minutiae(self) -> int:
        return len(self.minutiae)

    @property
    def num_endings(self) -> int:
        return sum(1 for m in self.minutiae if m.minutiae_type == "ending")

    @property
    def num_bifurcations(self) -> int:
        return sum(1 for m in self.minutiae if m.minutiae_type == "bifurcation")

    def coordinates(self) -> np.ndarray:
        """Return ``(N, 2)`` float32 array of ``[x, y]`` coordinates."""
        if not self.minutiae:
            return np.zeros((0, 2), dtype=np.float32)
        return np.array([[m.x, m.y] for m in self.minutiae], dtype=np.float32)

    def orientations(self) -> np.ndarray:
        """Return ``(N,)`` float32 array of directed orientations in ``[0, 2*pi)``."""
        if not self.minutiae:
            return np.zeros((0,), dtype=np.float32)
        return np.array([m.orientation for m in self.minutiae], dtype=np.float32)

    def types(self) -> np.ndarray:
        """Return ``(N,)`` int8 array (``0`` = ending, ``1`` = bifurcation)."""
        if not self.minutiae:
            return np.zeros((0,), dtype=np.int8)
        return np.array(
            [0 if m.minutiae_type == "ending" else 1 for m in self.minutiae],
            dtype=np.int8,
        )

    def qualities(self) -> np.ndarray:
        """Return ``(N,)`` float32 array of minutiae quality estimates."""
        if not self.minutiae:
            return np.zeros((0,), dtype=np.float32)
        return np.array([m.quality for m in self.minutiae], dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Serialize template to a JSON-compatible dictionary."""
        return {
            "template_id": self.template_id,
            "identity_id": self.identity_id,
            "database_name": self.database_name,
            "source_record_id": self.source_record_id,
            "image_height": int(self.image_height),
            "image_width": int(self.image_width),
            "num_minutiae": self.num_minutiae,
            "num_endings": self.num_endings,
            "num_bifurcations": self.num_bifurcations,
            "quality_summary": self.quality_summary,
            "minutiae": [m.to_dict() for m in self.minutiae],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FingerprintTemplate:
        """Reconstruct a ``FingerprintTemplate`` from a dictionary."""
        return cls(
            template_id=data["template_id"],
            identity_id=data["identity_id"],
            database_name=data["database_name"],
            source_record_id=data["source_record_id"],
            image_height=int(data["image_height"]),
            image_width=int(data["image_width"]),
            minutiae=tuple(Minutia.from_dict(m) for m in data["minutiae"]),
            quality_summary=dict(data.get("quality_summary", {})),
        )


def config_to_dict(cfg: ExtractionConfig | ValidationConfig) -> dict[str, Any]:
    """Serialize an extraction or validation config dataclass."""
    return asdict(cfg)
