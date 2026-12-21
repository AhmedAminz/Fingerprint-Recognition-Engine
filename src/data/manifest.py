"""Manifest generation and validation report export for FVC2004 B datasets.

Usage:
    python -m src.data.manifest --dataset-root data/raw/fvc2004 --output-dir data/manifests
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from src.data.loader import ALLOWED_DATABASES, FVCDatasetLoader
from src.data.models import MANIFEST_FIELDNAMES, DatasetRecord, DatasetValidationReport
from src.storage import load_csv, save_csv, save_json

logger = logging.getLogger(__name__)

COMBINED_MANIFEST_NAME = "fvc2004_manifest.csv"
VALIDATION_REPORT_NAME = "dataset_validation.json"


def generate_manifests(
    dataset_root: Path | str = "data/raw/fvc2004",
    output_dir: Path | str = "data/manifests",
    databases: Sequence[str] = ALLOWED_DATABASES,
) -> tuple[dict[str, Path], DatasetValidationReport]:
    """Discover images, validate integrity, and write CSV manifests + JSON report.

    Args:
        dataset_root: Directory containing FVC2004 B database folders.
        output_dir: Destination directory for manifests and validation JSON.
        databases: Canonical database names to include.

    Returns:
        Tuple of ``(written_paths, validation_report)``.
    """
    loader = FVCDatasetLoader(dataset_root=dataset_root, databases=databases)
    records, report = loader.load_all()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    by_db: dict[str, list[DatasetRecord]] = {db: [] for db in report.databases}
    for rec in records:
        by_db[rec.database_name].append(rec)

    for db_name, db_records in by_db.items():
        manifest_path = out_dir / f"{db_name}_manifest.csv"
        save_csv(
            rows=[rec.to_row() for rec in db_records],
            path=manifest_path,
            fieldnames=MANIFEST_FIELDNAMES,
        )
        written[db_name] = manifest_path
        logger.info("Wrote %s (%d rows)", manifest_path, len(db_records))

    combined_path = out_dir / COMBINED_MANIFEST_NAME
    save_csv(
        rows=[rec.to_row() for rec in records],
        path=combined_path,
        fieldnames=MANIFEST_FIELDNAMES,
    )
    written["combined"] = combined_path
    logger.info("Wrote %s (%d rows)", combined_path, len(records))

    report_path = out_dir / VALIDATION_REPORT_NAME
    save_json(report.to_dict(), report_path)
    written["validation_report"] = report_path
    logger.info("Wrote %s (is_valid=%s)", report_path, report.is_valid())

    return written, report


def load_manifest(path: Path | str) -> list[dict[str, str]]:
    """Load a generated dataset manifest CSV into a list of row dictionaries."""
    return load_csv(path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate CSV manifests and validation report for FVC2004 B datasets."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/fvc2004"),
        help="Path to the root folder containing DB1/DB2/DB3 directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/manifests"),
        help="Directory where CSV manifests and validation JSON will be written.",
    )
    parser.add_argument(
        "--databases",
        nargs="+",
        default=list(ALLOWED_DATABASES),
        choices=list(ALLOWED_DATABASES),
        help="Subset of canonical databases to include.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_parser().parse_args(argv)
    _, report = generate_manifests(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        databases=args.databases,
    )
    return 0 if report.is_valid() else 1


if __name__ == "__main__":
    raise SystemExit(main())
