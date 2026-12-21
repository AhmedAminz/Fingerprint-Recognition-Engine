"""Classical minutiae-based fingerprint recognition engine."""

from src.classical.matching import (
    match_baseline_centroid,
    match_hough_alignment,
    match_ransac_edge,
    match_templates,
)
from src.classical.matching_models import MatcherConfig, MatchPair, MatchResult, RigidTransform
from src.classical.minutiae_extraction import compute_crossing_number_map, extract_minutiae_cn
from src.classical.minutiae_validation import validate_minutiae
from src.classical.models import (
    ExtractionConfig,
    ExtractionResult,
    FingerprintTemplate,
    Minutia,
    ValidationConfig,
    ValidationResult,
)
from src.classical.templates import (
    build_template,
    extract_and_build_template,
    load_database_templates,
    load_template,
    save_template,
)

__all__ = [
    "ExtractionConfig",
    "ExtractionResult",
    "FingerprintTemplate",
    "MatchPair",
    "MatchResult",
    "MatcherConfig",
    "Minutia",
    "RigidTransform",
    "ValidationConfig",
    "ValidationResult",
    "build_template",
    "compute_crossing_number_map",
    "extract_and_build_template",
    "extract_minutiae_cn",
    "load_database_templates",
    "load_template",
    "match_baseline_centroid",
    "match_hough_alignment",
    "match_ransac_edge",
    "match_templates",
    "save_template",
    "validate_minutiae",
]
