"""Lightweight filesystem storage utilities (CSV, JSON, NPZ).

All persisted per-image artifacts should be keyed using composite identifiers
of the form ``<database_name>/<filename>`` so identically named images across
databases (e.g. ``DB1_B/101_1.tif`` vs ``DB2_B/101_1.tif``) never collide.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def validate_composite_id(record_id: str) -> tuple[str, str]:
    """Split and validate a composite identifier ``database_name/filename``.

    Raises:
        ValueError: If ``record_id`` does not contain exactly one ``/``
            separator or attempts path traversal.
    """
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("Composite ID must be a non-empty string.")
    if "\\" in record_id:
        raise ValueError(f"Composite ID must use '/' separator: {record_id!r}")
    parts = record_id.split("/")
    if len(parts) != 2:
        raise ValueError(
            f"Composite ID must have form '<database_name>/<filename>', got: {record_id!r}"
        )
    db_name, filename = parts
    if not db_name or not filename:
        raise ValueError(f"Composite ID has empty component: {record_id!r}")
    if db_name in {".", ".."} or filename in {".", ".."}:
        raise ValueError(f"Composite ID must not contain traversal segments: {record_id!r}")
    return db_name, filename


def composite_id_to_path(
    base_dir: Path | str,
    record_id: str,
    suffix: str | None = None,
) -> Path:
    """Map a composite ID ``<database_name>/<filename>`` to a safe file path.

    Args:
        base_dir: Root directory for stored artifacts.
        record_id: Composite identifier (e.g. ``"DB1_B/101_1.tif"``).
        suffix: Optional replacement suffix including leading dot (e.g. ``".npz"``).
            If omitted, the original filename is preserved.

    Returns:
        Path under ``base_dir`` preserving database namespace isolation.
    """
    db_name, filename = validate_composite_id(record_id)
    target_name = f"{Path(filename).stem}{suffix}" if suffix is not None else filename
    root = Path(base_dir).resolve()
    candidate = (root / db_name / target_name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Resolved path escapes base directory: {candidate}") from exc
    return candidate


def save_csv(
    rows: Sequence[Mapping[str, Any]],
    path: Path | str,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Write a sequence of row dictionaries to a UTF-8 CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError("Cannot infer CSV fieldnames from an empty row sequence.")
        fieldnames = list(rows[0].keys())
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return target


def load_csv(path: Path | str) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of row dictionaries."""
    target = Path(path)
    with target.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_json(data: Any, path: Path | str, indent: int = 2) -> Path:
    """Serialize data to a formatted UTF-8 JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, sort_keys=True)
        fh.write("\n")
    return target


def load_json(path: Path | str) -> Any:
    """Deserialize a UTF-8 JSON file."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_npz(
    arrays: Mapping[str, np.ndarray],
    path: Path | str,
    compressed: bool = True,
) -> Path:
    """Save named NumPy arrays to a ``.npz`` archive."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    saver(target, **arrays)
    return target


def load_npz(path: Path | str) -> dict[str, np.ndarray]:
    """Load all named arrays from a ``.npz`` archive into memory."""
    target = Path(path)
    with np.load(target, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}
