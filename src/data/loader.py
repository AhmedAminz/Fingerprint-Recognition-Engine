"""Reusable FVC2004 B dataset discovery, parsing, and validation loader.

Supported logical databases are ``DB1_B``, ``DB2_B``, and ``DB3_B``. DB4 and
A subsets are explicitly excluded. The loader accepts flexible directory naming
(e.g. ``DB1`` or ``DB1_B``) discovered on disk while normalizing provenance to
canonical ``DB{1,2,3}_B`` names and never modifying raw images.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from src.data.models import DatabaseSummary, DatasetRecord, DatasetValidationReport

logger = logging.getLogger(__name__)

ALLOWED_DATABASES: tuple[str, ...] = ("DB1_B", "DB2_B", "DB3_B")

# Map accepted lowercase folder aliases to canonical database names.
_DIR_ALIASES: dict[str, str] = {
    "db1": "DB1_B",
    "db1_b": "DB1_B",
    "db2": "DB2_B",
    "db2_b": "DB2_B",
    "db3": "DB3_B",
    "db3_b": "DB3_B",
}

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg"})

_FILENAME_PATTERN = re.compile(r"^(?P<finger>\d+)_(?P<impression>\d+)$")


def normalize_database_name(dir_name: str) -> str | None:
    """Map a discovered directory name to a canonical FVC2004 B database name.

    Returns ``None`` for unrecognized or excluded directories (e.g. ``DB4``).
    """
    return _DIR_ALIASES.get(dir_name.strip().lower())


def parse_fvc_filename(filename: str) -> tuple[str, int]:
    """Parse ``(finger_id, impression_id)`` from an FVC2004 filename.

    Example:
        ``"101_5.tif"`` -> ``("101", 5)``

    Raises:
        ValueError: If the filename stem does not match ``<digits>_<digits>`` or
            if ``impression_id`` is less than 1.
    """
    stem = Path(filename).stem
    match = _FILENAME_PATTERN.match(stem)
    if match is None:
        raise ValueError(
            f"Filename {filename!r} does not match expected '<finger>_<impression>.<ext>' format."
        )
    finger_id = match.group("finger")
    impression_id = int(match.group("impression"))
    if impression_id < 1:
        raise ValueError(f"Impression ID must be >= 1 in filename {filename!r}, got {impression_id}.")
    return finger_id, impression_id


def compute_sha256(path: Path) -> str:
    """Compute hex-encoded SHA-256 checksum for a file without loading it fully into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FVCDatasetLoader:
    """Discovers, parses, and validates FVC2004 DB1_B, DB2_B, and DB3_B images."""

    def __init__(
        self,
        dataset_root: Path | str = "data/raw/fvc2004",
        databases: Sequence[str] = ALLOWED_DATABASES,
        extensions: frozenset[str] = IMAGE_EXTENSIONS,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.extensions = frozenset(ext.lower() for ext in extensions)
        requested = tuple(databases)
        invalid = [db for db in requested if db not in ALLOWED_DATABASES]
        if invalid:
            raise ValueError(
                f"Unsupported database(s): {invalid}. Allowed databases are {ALLOWED_DATABASES}."
            )
        self.databases = requested

    def discover_databases(self) -> dict[str, Path]:
        """Locate subdirectories corresponding to the configured FVC2004 B databases.

        Raises:
            FileNotFoundError: If ``dataset_root`` does not exist.
            ValueError: If two directories map to the same canonical database name.
        """
        if not self.dataset_root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.dataset_root}")

        discovered: dict[str, Path] = {}
        for entry in sorted(self.dataset_root.iterdir()):
            if not entry.is_dir():
                continue
            canonical = normalize_database_name(entry.name)
            if canonical is None:
                logger.debug("Ignoring non-target directory: %s", entry.name)
                continue
            if canonical not in self.databases:
                continue
            if canonical in discovered:
                raise ValueError(
                    f"Ambiguous directories for {canonical}: {discovered[canonical]} and {entry}"
                )
            discovered[canonical] = entry
        return discovered

    def _inspect_image(self, image_path: Path, database_name: str, source_dir: str) -> DatasetRecord:
        """Build a validated ``DatasetRecord`` for a single discovered image file."""
        filename = image_path.name
        record_id = f"{database_name}/{filename}"
        finger_id, impression_id = parse_fvc_filename(filename)
        identity_id = f"{database_name}/{finger_id}"
        rel_path = image_path.relative_to(self.dataset_root).as_posix()
        file_size = image_path.stat().st_size
        sha256 = compute_sha256(image_path)

        is_readable = False
        error = ""
        img_format = ""
        mode = ""
        width = 0
        height = 0
        dpi_x: float | None = None
        dpi_y: float | None = None

        try:
            with Image.open(image_path) as img:
                img.load()
                is_readable = True
                img_format = img.format or ""
                mode = img.mode
                width, height = img.size
                dpi = img.info.get("dpi")
                if isinstance(dpi, tuple) and len(dpi) == 2:
                    dpi_x = float(dpi[0])
                    dpi_y = float(dpi[1])
        except Exception as exc:  # noqa: BLE001 — capture any decode error for validation report
            error = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to read image %s: %s", record_id, error)

        return DatasetRecord(
            record_id=record_id,
            database_name=database_name,
            identity_id=identity_id,
            finger_id=finger_id,
            impression_id=impression_id,
            filename=filename,
            relative_path=rel_path,
            source_dir=source_dir,
            is_readable=is_readable,
            error=error,
            format=img_format,
            mode=mode,
            width=width,
            height=height,
            dpi_x=dpi_x,
            dpi_y=dpi_y,
            file_size_bytes=file_size,
            sha256=sha256,
        )

    def load_database(self, database_name: str) -> tuple[list[DatasetRecord], list[str]]:
        """Load and validate all image records for a single database.

        Returns:
            Tuple of ``(records, unparsed_files)`` sorted deterministically.
        """
        if database_name not in self.databases:
            raise ValueError(f"Database {database_name!r} is not enabled in this loader.")
        discovered = self.discover_databases()
        if database_name not in discovered:
            raise FileNotFoundError(
                f"Directory for database {database_name!r} not found under {self.dataset_root}"
            )

        db_dir = discovered[database_name]
        image_paths = sorted(
            p for p in db_dir.rglob("*") if p.is_file() and p.suffix.lower() in self.extensions
        )

        records: list[DatasetRecord] = []
        unparsed_files: list[str] = []
        for path in image_paths:
            try:
                record = self._inspect_image(path, database_name=database_name, source_dir=db_dir.name)
            except ValueError as exc:
                rel = path.relative_to(self.dataset_root).as_posix()
                logger.warning("Skipping unparsed file %s: %s", rel, exc)
                unparsed_files.append(rel)
                continue
            records.append(record)

        records.sort(key=lambda r: (r.finger_id, r.impression_id, r.filename))
        return records, unparsed_files

    def load_all(self) -> tuple[list[DatasetRecord], DatasetValidationReport]:
        """Discover, load, and validate all configured FVC2004 B databases."""
        discovered = self.discover_databases()
        if not discovered:
            raise FileNotFoundError(
                f"No supported FVC2004 B directories found under {self.dataset_root}"
            )

        all_records: list[DatasetRecord] = []
        db_summaries: dict[str, DatabaseSummary] = {}
        global_hashes: dict[str, list[str]] = defaultdict(list)

        for db_name in self.databases:
            if db_name not in discovered:
                logger.warning("Configured database %s not found under %s", db_name, self.dataset_root)
                continue
            records, unparsed = self.load_database(db_name)
            all_records.extend(records)

            for rec in records:
                global_hashes[rec.sha256].append(rec.record_id)

            db_summaries[db_name] = self._summarize_database(
                database_name=db_name,
                source_dir=discovered[db_name].name,
                records=records,
                unparsed_files=unparsed,
            )

        cross_db_dups = {
            digest: sorted(ids)
            for digest, ids in global_hashes.items()
            if len({rid.split("/", 1)[0] for rid in ids}) > 1
        }

        report = DatasetValidationReport(
            dataset_root=self.dataset_root.as_posix(),
            total_records=len(all_records),
            readable_records=sum(1 for r in all_records if r.is_readable),
            unreadable_records=sum(1 for r in all_records if not r.is_readable),
            unique_record_ids=len({r.record_id for r in all_records}),
            unique_hashes=len(global_hashes),
            cross_database_duplicate_hashes=cross_db_dups,
            databases=db_summaries,
        )
        return all_records, report

    def resolve_image_path(self, record: DatasetRecord) -> Path:
        """Resolve the filesystem path for a ``DatasetRecord``."""
        return self.dataset_root / record.relative_path

    @staticmethod
    def _summarize_database(
        database_name: str,
        source_dir: str,
        records: Sequence[DatasetRecord],
        unparsed_files: Sequence[str],
    ) -> DatabaseSummary:
        record_id_counts = Counter(r.record_id for r in records)
        slot_counts = Counter((r.identity_id, r.impression_id) for r in records)
        hash_map: dict[str, list[str]] = defaultdict(list)
        identity_counts: Counter[str] = Counter()
        dim_counts: Counter[str] = Counter()
        mode_counts: Counter[str] = Counter()
        format_counts: Counter[str] = Counter()

        for rec in records:
            hash_map[rec.sha256].append(rec.record_id)
            identity_counts[rec.identity_id] += 1
            if rec.is_readable:
                dim_counts[f"{rec.width}x{rec.height}"] += 1
                mode_counts[rec.mode] += 1
                format_counts[rec.format] += 1

        return DatabaseSummary(
            database_name=database_name,
            source_dir=source_dir,
            total_records=len(records),
            readable_records=sum(1 for r in records if r.is_readable),
            unreadable_records=sum(1 for r in records if not r.is_readable),
            num_identities=len(identity_counts),
            impressions_per_identity=dict(sorted(identity_counts.items())),
            image_dimensions=dict(sorted(dim_counts.items())),
            modes=dict(sorted(mode_counts.items())),
            formats=dict(sorted(format_counts.items())),
            duplicate_record_ids=sorted(rid for rid, c in record_id_counts.items() if c > 1),
            duplicate_identity_impressions=sorted(
                f"{ident}_{imp}" for (ident, imp), c in slot_counts.items() if c > 1
            ),
            duplicate_hashes={h: sorted(ids) for h, ids in hash_map.items() if len(ids) > 1},
            unparsed_files=sorted(unparsed_files),
        )
