"""Structured output containers for the shared preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.preprocessing.config import PreprocessingConfig

STAGE_ORDER: tuple[str, ...] = (
    "grayscale",
    "normalized",
    "roi_mask",
    "orientation",
    "frequency",
    "enhanced",
    "binary",
    "skeleton",
)


@dataclass
class StageOutput:
    """Output and provenance metadata for a single preprocessing stage.

    Attributes:
        name: Canonical stage key (one of ``STAGE_ORDER``).
        title: Human-readable display title.
        algorithm: Short name of the algorithm applied.
        description: Concise explanation of what this stage computes.
        image: Stage output array (2-D NumPy array).
        parameters: Key parameter values used for this stage.
        elapsed_ms: Wall-clock runtime of this stage in milliseconds.
        metadata: Computed diagnostics (e.g., ROI coverage, valid frequency ratio).
    """

    name: str
    title: str
    algorithm: str
    description: str
    image: np.ndarray
    parameters: dict[str, Any]
    elapsed_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessingResult:
    """Complete result returned by the shared preprocessing pipeline.

    Preserves every intermediate representation required by both the classical
    minutiae engine (skeleton, orientation, ROI, coherence) and the deep
    learning engine (enhanced grayscale, normalized grayscale, etc.).
    """

    record_id: str
    database_name: str
    image_shape: tuple[int, int]
    config: PreprocessingConfig
    grayscale: np.ndarray
    normalized: np.ndarray
    roi_mask: np.ndarray
    orientation: np.ndarray
    orientation_coherence: np.ndarray
    frequency: np.ndarray
    enhanced: np.ndarray
    binary: np.ndarray
    skeleton: np.ndarray
    stages: dict[str, StageOutput]
    total_time_ms: float

    def get_stage(self, name: str) -> StageOutput:
        """Retrieve a stage output by canonical name."""
        if name not in self.stages:
            raise KeyError(f"Unknown preprocessing stage {name!r}. Valid stages: {STAGE_ORDER}")
        return self.stages[name]

    def stage_timings_ms(self) -> dict[str, float]:
        """Return per-stage processing times in milliseconds."""
        return {name: self.stages[name].elapsed_ms for name in STAGE_ORDER if name in self.stages}

    def to_arrays_dict(self) -> dict[str, np.ndarray]:
        """Export all array outputs for compact NPZ serialization."""
        return {
            "grayscale": self.grayscale,
            "normalized": self.normalized,
            "roi_mask": self.roi_mask,
            "orientation": self.orientation,
            "orientation_coherence": self.orientation_coherence,
            "frequency": self.frequency,
            "enhanced": self.enhanced,
            "binary": self.binary,
            "skeleton": self.skeleton,
        }

    def summary_metadata(self) -> dict[str, Any]:
        """Export JSON-serializable metadata describing this preprocessing run."""
        return {
            "record_id": self.record_id,
            "database_name": self.database_name,
            "image_shape": list(self.image_shape),
            "config_name": self.config.name,
            "total_time_ms": round(self.total_time_ms, 3),
            "stage_timings_ms": {k: round(v, 3) for k, v in self.stage_timings_ms().items()},
            "stage_metadata": {
                name: self.stages[name].metadata for name in STAGE_ORDER if name in self.stages
            },
            "config": self.config.to_dict(),
        }
