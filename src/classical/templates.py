"""Fingerprint template generation and filesystem JSON persistence.

Each impression yields its own template keyed by composite ``record_id``
(``<database_name>/<filename>``). Multiple templates per identity are preserved
without merging or averaging impressions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.classical.minutiae_extraction import extract_minutiae_cn
from src.classical.minutiae_validation import validate_minutiae
from src.classical.models import (
    ExtractionConfig,
    ExtractionResult,
    FingerprintTemplate,
    ValidationConfig,
    ValidationResult,
    config_to_dict,
)
from src.storage import composite_id_to_path, load_json, save_json


def build_template(
    record_id: str,
    identity_id: str,
    database_name: str,
    image_shape: tuple[int, int],
    validation_result: ValidationResult,
    extraction_result: ExtractionResult | None = None,
    roi_mask: np.ndarray | None = None,
    coherence_map: np.ndarray | None = None,
    extraction_config: ExtractionConfig | None = None,
    validation_config: ValidationConfig | None = None,
    template_config_name: str = "cn_hwj_v1",
) -> FingerprintTemplate:
    """Convert validated minutiae into an immutable ``FingerprintTemplate``."""
    qualities = [m.quality for m in validation_result.validated]
    quality_summary: dict[str, Any] = {
        "template_config_name": template_config_name,
        "num_candidates": validation_result.num_candidates,
        "num_validated": len(validation_result.validated),
        "num_rejected": len(validation_result.rejected),
        "rejection_counts": dict(validation_result.rejection_counts),
        "mean_minutia_quality": round(float(np.mean(qualities)), 4) if qualities else 0.0,
        "validation_time_ms": round(float(validation_result.elapsed_ms), 3),
    }
    if extraction_result is not None:
        quality_summary["extraction_time_ms"] = round(float(extraction_result.elapsed_ms), 3)
        quality_summary["cn_counts"] = {str(k): int(v) for k, v in extraction_result.cn_counts.items()}
    if roi_mask is not None:
        quality_summary["roi_coverage_pct"] = round(float(np.mean(roi_mask > 0)) * 100.0, 2)
    if coherence_map is not None and roi_mask is not None and np.any(roi_mask > 0):
        quality_summary["mean_coherence_in_roi"] = round(
            float(np.mean(coherence_map[roi_mask > 0])), 4
        )
    if extraction_config is not None:
        quality_summary["extraction_config"] = config_to_dict(extraction_config)
    if validation_config is not None:
        quality_summary["validation_config"] = config_to_dict(validation_config)

    return FingerprintTemplate(
        template_id=record_id,
        identity_id=identity_id,
        database_name=database_name,
        source_record_id=record_id,
        image_height=int(image_shape[0]),
        image_width=int(image_shape[1]),
        minutiae=tuple(validation_result.validated),
        quality_summary=quality_summary,
    )


def extract_and_build_template(
    skeleton: np.ndarray,
    roi_mask: np.ndarray,
    orientation_field: np.ndarray,
    coherence_map: np.ndarray,
    record_id: str,
    identity_id: str,
    database_name: str,
    extraction_config: ExtractionConfig | None = None,
    validation_config: ValidationConfig | None = None,
    template_config_name: str = "cn_hwj_v1",
) -> tuple[FingerprintTemplate, ExtractionResult, ValidationResult]:
    """Run CN extraction, validation, and template creation from shared preprocessing outputs."""
    ext_cfg = extraction_config or ExtractionConfig()
    val_cfg = validation_config or ValidationConfig()
    extraction = extract_minutiae_cn(
        skeleton=skeleton,
        roi_mask=roi_mask,
        orientation_field=orientation_field,
        coherence_map=coherence_map,
        config=ext_cfg,
    )
    validation = validate_minutiae(
        candidates=extraction.candidates,
        skeleton=skeleton,
        roi_mask=roi_mask,
        coherence_map=coherence_map,
        config=val_cfg,
    )
    template = build_template(
        record_id=record_id,
        identity_id=identity_id,
        database_name=database_name,
        image_shape=(int(skeleton.shape[0]), int(skeleton.shape[1])),
        validation_result=validation,
        extraction_result=extraction,
        roi_mask=roi_mask,
        coherence_map=coherence_map,
        extraction_config=ext_cfg,
        validation_config=val_cfg,
        template_config_name=template_config_name,
    )
    return template, extraction, validation


def save_template(
    template: FingerprintTemplate,
    templates_dir: Path | str = "data/templates",
    config_name: str = "cn_hwj_v1",
) -> Path:
    """Save a ``FingerprintTemplate`` as JSON under ``<templates_dir>/<config_name>/<DB>/<stem>.json``."""
    root = Path(templates_dir) / config_name
    out_path = composite_id_to_path(root, template.template_id, suffix=".json")
    return save_json(template.to_dict(), out_path)


def load_template(
    record_id: str,
    templates_dir: Path | str = "data/templates",
    config_name: str = "cn_hwj_v1",
) -> FingerprintTemplate:
    """Load a persisted ``FingerprintTemplate`` by composite ``record_id``."""
    root = Path(templates_dir) / config_name
    path = composite_id_to_path(root, record_id, suffix=".json")
    return FingerprintTemplate.from_dict(load_json(path))


def load_database_templates(
    database_name: str,
    templates_dir: Path | str = "data/templates",
    config_name: str = "cn_hwj_v1",
) -> list[FingerprintTemplate]:
    """Load all persisted templates belonging to a single database namespace."""
    db_dir = Path(templates_dir) / config_name / database_name
    if not db_dir.exists():
        raise FileNotFoundError(f"Template directory not found: {db_dir}")
    paths = sorted(db_dir.glob("*.json"))
    return [FingerprintTemplate.from_dict(load_json(p)) for p in paths]
