"""Shared 8-stage fingerprint preprocessing pipeline."""

from src.preprocessing.config import (
    BinarizationConfig,
    FrequencyConfig,
    GaborEnhancementConfig,
    NormalizationConfig,
    OrientationConfig,
    PreprocessingConfig,
    ROISegmentationConfig,
    ThinningConfig,
)
from src.preprocessing.enhancement import (
    binarize_image,
    build_gabor_kernel,
    enhance_gabor,
    enhanced_to_uint8,
    thin_zhang_suen,
)
from src.preprocessing.models import STAGE_ORDER, PreprocessingResult, StageOutput
from src.preprocessing.normalization import load_grayscale, normalize_image, segment_roi
from src.preprocessing.pipeline import (
    PreprocessingPipeline,
    load_cached_preprocessing,
    load_config,
    save_config,
    save_preprocessing_result,
)
from src.preprocessing.ridge_features import estimate_frequency, estimate_orientation

__all__ = [
    "STAGE_ORDER",
    "BinarizationConfig",
    "FrequencyConfig",
    "GaborEnhancementConfig",
    "NormalizationConfig",
    "OrientationConfig",
    "PreprocessingConfig",
    "PreprocessingPipeline",
    "PreprocessingResult",
    "ROISegmentationConfig",
    "StageOutput",
    "ThinningConfig",
    "binarize_image",
    "build_gabor_kernel",
    "enhance_gabor",
    "enhanced_to_uint8",
    "estimate_frequency",
    "estimate_orientation",
    "load_cached_preprocessing",
    "load_config",
    "load_grayscale",
    "normalize_image",
    "save_config",
    "save_preprocessing_result",
    "segment_roi",
    "thin_zhang_suen",
]
