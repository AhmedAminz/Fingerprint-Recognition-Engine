"""Data models for FVC2004 dataset records and validation reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


MANIFEST_FIELDNAMES: tuple[str, ...] = (
    "record_id",
    "database_name",
    "identity_id",
    "finger_id",
    "impression_id",
    "filename",
    "relative_path",
    "source_dir",
    "is_readable",
    "error",
    "format",
    "mode",
    "width",
    "height",
    "dpi_x",
    "dpi_y",
    "file_size_bytes",
    "sha256",
)


@dataclass(frozen=True)
class DatasetRecord:
    """Metadata record for a single fingerprint image.

    Attributes:
        record_id: Globally unique composite identifier ``<database_name>/<filename>``.
        database_name: Canonical FVC2004 B database name (``DB1_B``, ``DB2_B``, or ``DB3_B``).
        identity_id: Database-scoped identity identifier ``<database_name>/<finger_id>``.
        finger_id: Raw finger number parsed from filename (e.g. ``"101"``).
        impression_id: Impression index parsed from filename (1-based integer).
        filename: Image basename (e.g. ``"101_1.tif"``). Not unique across databases.
        relative_path: Path relative to the project/dataset root, using POSIX slashes.
        source_dir: Actual directory name containing the image (e.g. ``"DB1"``).
        is_readable: Whether PIL successfully opened and decoded the image.
        error: Error message if unreadable or malformed, otherwise empty string.
        format: Image file format reported by PIL (e.g. ``"TIFF"``).
        mode: Image color mode reported by PIL (e.g. ``"L"``).
        width: Image width in pixels.
        height: Image height in pixels.
        dpi_x: Horizontal DPI tag from file metadata (if available).
        dpi_y: Vertical DPI tag from file metadata (if available).
        file_size_bytes: Raw file size on disk in bytes.
        sha256: Hex-encoded SHA-256 checksum of raw file bytes.
    """

    record_id: str
    database_name: str
    identity_id: str
    finger_id: str
    impression_id: int
    filename: str
    relative_path: str
    source_dir: str
    is_readable: bool
    error: str
    format: str
    mode: str
    width: int
    height: int
    dpi_x: float | None
    dpi_y: float | None
    file_size_bytes: int
    sha256: str

    def to_row(self) -> dict[str, Any]:
        """Convert record to a CSV-serializable dictionary in canonical column order."""
        raw = asdict(self)
        return {field: ("" if raw[field] is None else raw[field]) for field in MANIFEST_FIELDNAMES}


@dataclass(frozen=True)
class DatabaseSummary:
    """Validation summary for a single FVC2004 B database."""

    database_name: str
    source_dir: str
    total_records: int
    readable_records: int
    unreadable_records: int
    num_identities: int
    impressions_per_identity: dict[str, int]
    image_dimensions: dict[str, int]
    modes: dict[str, int]
    formats: dict[str, int]
    duplicate_record_ids: list[str]
    duplicate_identity_impressions: list[str]
    duplicate_hashes: dict[str, list[str]]
    unparsed_files: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert summary to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class DatasetValidationReport:
    """Validation summary across all discovered FVC2004 B databases."""

    dataset_root: str
    total_records: int
    readable_records: int
    unreadable_records: int
    unique_record_ids: int
    unique_hashes: int
    cross_database_duplicate_hashes: dict[str, list[str]]
    databases: dict[str, DatabaseSummary]

    def is_valid(self) -> bool:
        """Return True when all records are readable with no duplicates or parse errors."""
        if self.unreadable_records > 0:
            return False
        if self.cross_database_duplicate_hashes:
            return False
        for db in self.databases.values():
            if (
                db.duplicate_record_ids
                or db.duplicate_identity_impressions
                or db.duplicate_hashes
                or db.unparsed_files
            ):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return {
            "dataset_root": self.dataset_root,
            "is_valid": self.is_valid(),
            "total_records": self.total_records,
            "readable_records": self.readable_records,
            "unreadable_records": self.unreadable_records,
            "unique_record_ids": self.unique_record_ids,
            "unique_hashes": self.unique_hashes,
            "cross_database_duplicate_hashes": self.cross_database_duplicate_hashes,
            "databases": {name: db.to_dict() for name, db in self.databases.items()},
        }
