"""Configuration dataclasses for the shared fingerprint preprocessing pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class NormalizationConfig:
    """Parameters for Hong-Wan-Jain global intensity normalization."""

    target_mean: float = 100.0
    target_variance: float = 100.0
    eps: float = 1e-6


@dataclass(frozen=True)
class ROISegmentationConfig:
    """Parameters for variance/gradient-based ROI segmentation.

    Uses local block standard deviation (rather than a fixed intensity threshold)
    so bright-background (DB1_B), bordered (DB2_B), and dark-background (DB3_B)
    sensors are handled uniformly.
    """

    block_size: int = 16
    std_threshold_ratio: float = 0.30
    min_std_threshold: float = 1.0
    morph_closing_size: int = 2
    border_margin: int = 4
    keep_largest_component: bool = True
    fill_holes: bool = True
    erode_iterations: int = 1


@dataclass(frozen=True)
class OrientationConfig:
    """Parameters for squared-gradient ridge orientation estimation."""

    block_size: int = 16
    gradient_sigma: float = 1.0
    smooth_sigma: float = 1.5
    eps: float = 1e-6


@dataclass(frozen=True)
class FrequencyConfig:
    """Parameters for Hong-Wan-Jain oriented x-signature ridge frequency estimation."""

    block_size: int = 32
    window_width: int = 15
    min_wavelength: float = 5.0
    max_wavelength: float = 15.0
    min_peak_prominence_ratio: float = 0.15
    fallback_frequency: float = 0.11


@dataclass(frozen=True)
class GaborEnhancementConfig:
    """Parameters for oriented Gabor filter bank enhancement."""

    kernel_size: int = 15
    sigma_x_factor: float = 0.65
    sigma_y_factor: float = 0.65
    num_orientations: int = 16
    min_frequency: float = 1.0 / 15.0
    max_frequency: float = 1.0 / 5.0
    frequency_quantization: float = 0.01


@dataclass(frozen=True)
class BinarizationConfig:
    """Parameters for fingerprint binarization.

    When applied to zero-centered Gabor-enhanced images, negative responses
    correspond to dark ridges and positive responses to bright valleys.
    """

    method: str = "gabor_zero"  # "gabor_zero" or "adaptive_mean"
    threshold: float = 0.0
    adaptive_window: int = 15
    adaptive_offset: float = 2.0
    invert_ridges: bool = True
    min_component_area: int = 16


@dataclass(frozen=True)
class ThinningConfig:
    """Parameters for Zhang-Suen skeletonization."""

    max_iterations: int = 100


@dataclass(frozen=True)
class PreprocessingConfig:
    """Top-level configuration aggregating all shared preprocessing stages."""

    name: str = "default_hwj_v1"
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    roi: ROISegmentationConfig = field(default_factory=ROISegmentationConfig)
    orientation: OrientationConfig = field(default_factory=OrientationConfig)
    frequency: FrequencyConfig = field(default_factory=FrequencyConfig)
    enhancement: GaborEnhancementConfig = field(default_factory=GaborEnhancementConfig)
    binarization: BinarizationConfig = field(default_factory=BinarizationConfig)
    thinning: ThinningConfig = field(default_factory=ThinningConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessingConfig:
        """Reconstruct a ``PreprocessingConfig`` from a dictionary."""
        return cls(
            name=data.get("name", "default_hwj_v1"),
            normalization=NormalizationConfig(**data.get("normalization", {})),
            roi=ROISegmentationConfig(**data.get("roi", {})),
            orientation=OrientationConfig(**data.get("orientation", {})),
            frequency=FrequencyConfig(**data.get("frequency", {})),
            enhancement=GaborEnhancementConfig(**data.get("enhancement", {})),
            binarization=BinarizationConfig(**data.get("binarization", {})),
            thinning=ThinningConfig(**data.get("thinning", {})),
        )
