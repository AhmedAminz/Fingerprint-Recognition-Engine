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
from src.classical.recognition import (
    aggregate_template_scores,
    group_gallery_by_identity,
    identify_probe,
    verify_identity,
)
from src.classical.recognition_models import (
    UNKNOWN_IDENTITY,
    IdentificationResult,
    IdentityCandidate,
    VerificationResult,
)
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
    "IdentificationResult",
    "IdentityCandidate",
    "MatchPair",
    "MatchResult",
    "MatcherConfig",
    "Minutia",
    "RigidTransform",
    "UNKNOWN_IDENTITY",
    "ValidationConfig",
    "ValidationResult",
    "VerificationResult",
    "aggregate_template_scores",
    "build_template",
    "compute_crossing_number_map",
    "extract_and_build_template",
    "extract_minutiae_cn",
    "group_gallery_by_identity",
    "identify_probe",
    "load_database_templates",
    "load_template",
    "match_baseline_centroid",
    "match_hough_alignment",
    "match_ransac_edge",
    "match_templates",
    "save_template",
    "validate_minutiae",
    "verify_identity",
]
