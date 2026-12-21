"""Classical minutiae-based fingerprint recognition engine."""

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
    "Minutia",
    "ValidationConfig",
    "ValidationResult",
    "build_template",
    "compute_crossing_number_map",
    "extract_and_build_template",
    "extract_minutiae_cn",
    "load_database_templates",
    "load_template",
    "save_template",
    "validate_minutiae",
]
