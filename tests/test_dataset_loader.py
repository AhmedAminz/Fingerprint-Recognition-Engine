"""Unit and integration tests for FVC2004 B dataset loader and manifest generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data import (
    ALLOWED_DATABASES,
    MANIFEST_FIELDNAMES,
    FVCDatasetLoader,
    normalize_database_name,
    parse_fvc_filename,
)
from src.data.manifest import COMBINED_MANIFEST_NAME, VALIDATION_REPORT_NAME, generate_manifests
from src.storage import load_csv, load_json


REAL_DATASET_ROOT = Path("data/raw/fvc2004")


def _write_gray_tiff(path: Path, value: int, size: tuple[int, int] = (32, 24)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0]), value, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(path, format="TIFF")


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("DB1", "DB1_B"),
        ("db1", "DB1_B"),
        ("DB1_B", "DB1_B"),
        ("DB2", "DB2_B"),
        ("db2_b", "DB2_B"),
        ("DB3", "DB3_B"),
        ("DB3_B", "DB3_B"),
        ("DB4", None),
        ("DB4_B", None),
        ("DB1_A", None),
        ("other", None),
    ],
)
def test_normalize_database_name(raw_name: str, expected: str | None) -> None:
    assert normalize_database_name(raw_name) == expected


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("101_1.tif", ("101", 1)),
        ("110_8.tif", ("110", 8)),
        ("001_12.png", ("001", 12)),
    ],
)
def test_parse_fvc_filename_valid(filename: str, expected: tuple[str, int]) -> None:
    assert parse_fvc_filename(filename) == expected


@pytest.mark.parametrize(
    "bad_filename",
    ["101.tif", "101_0.tif", "abc_1.tif", "101_1_extra.tif", "README.tif"],
)
def test_parse_fvc_filename_invalid(bad_filename: str) -> None:
    with pytest.raises(ValueError):
        parse_fvc_filename(bad_filename)


def test_loader_rejects_db4() -> None:
    with pytest.raises(ValueError, match="Unsupported database"):
        FVCDatasetLoader(databases=("DB1_B", "DB4_B"))


def test_loader_isolates_namespaces_for_identical_filenames(tmp_path: Path) -> None:
    _write_gray_tiff(tmp_path / "DB1" / "101_1.tif", value=10, size=(32, 24))
    _write_gray_tiff(tmp_path / "DB2" / "101_1.tif", value=20, size=(28, 30))
    _write_gray_tiff(tmp_path / "DB3_B" / "101_1.tif", value=30, size=(20, 32))
    # DB4 must be ignored even if present.
    _write_gray_tiff(tmp_path / "DB4" / "101_1.tif", value=40, size=(20, 20))

    loader = FVCDatasetLoader(tmp_path)
    records, report = loader.load_all()

    assert report.is_valid()
    assert len(records) == 3
    assert {r.record_id for r in records} == {
        "DB1_B/101_1.tif",
        "DB2_B/101_1.tif",
        "DB3_B/101_1.tif",
    }
    assert {r.identity_id for r in records} == {"DB1_B/101", "DB2_B/101", "DB3_B/101"}
    assert report.databases["DB1_B"].source_dir == "DB1"
    assert report.databases["DB3_B"].source_dir == "DB3_B"
    assert "DB4_B" not in report.databases


def test_loader_detects_corrupt_image_and_unparsed_file(tmp_path: Path) -> None:
    db_dir = tmp_path / "DB1"
    _write_gray_tiff(db_dir / "101_1.tif", value=50)
    (db_dir / "101_2.tif").write_bytes(b"not a valid tiff file")
    _write_gray_tiff(db_dir / "unexpected_name.tif", value=60)

    loader = FVCDatasetLoader(tmp_path, databases=("DB1_B",))
    records, report = loader.load_all()

    assert not report.is_valid()
    assert len(records) == 2
    assert report.readable_records == 1
    assert report.unreadable_records == 1
    assert report.databases["DB1_B"].unparsed_files == ["DB1/unexpected_name.tif"]


def test_loader_detects_within_and_cross_db_duplicate_hashes(tmp_path: Path) -> None:
    _write_gray_tiff(tmp_path / "DB1" / "101_1.tif", value=99)
    _write_gray_tiff(tmp_path / "DB1" / "101_2.tif", value=99)
    _write_gray_tiff(tmp_path / "DB2" / "101_1.tif", value=99)

    loader = FVCDatasetLoader(tmp_path, databases=("DB1_B", "DB2_B"))
    _, report = loader.load_all()

    assert not report.is_valid()
    assert len(report.databases["DB1_B"].duplicate_hashes) == 1
    assert len(report.cross_database_duplicate_hashes) == 1
    dup_ids = next(iter(report.cross_database_duplicate_hashes.values()))
    assert dup_ids == ["DB1_B/101_1.tif", "DB1_B/101_2.tif", "DB2_B/101_1.tif"]


def test_loader_rejects_ambiguous_directories(tmp_path: Path) -> None:
    _write_gray_tiff(tmp_path / "DB1" / "101_1.tif", value=1)
    _write_gray_tiff(tmp_path / "DB1_B" / "101_2.tif", value=2)

    loader = FVCDatasetLoader(tmp_path, databases=("DB1_B",))
    with pytest.raises(ValueError, match="Ambiguous directories"):
        loader.discover_databases()


def test_generate_manifests_writes_expected_files(tmp_path: Path) -> None:
    dataset_root = tmp_path / "raw"
    out_dir = tmp_path / "manifests"
    _write_gray_tiff(dataset_root / "DB1" / "101_1.tif", value=11)
    _write_gray_tiff(dataset_root / "DB2" / "101_1.tif", value=22)

    written, report = generate_manifests(
        dataset_root=dataset_root,
        output_dir=out_dir,
        databases=("DB1_B", "DB2_B"),
    )

    assert report.is_valid()
    assert set(written.keys()) == {"DB1_B", "DB2_B", "combined", "validation_report"}
    combined_rows = load_csv(out_dir / COMBINED_MANIFEST_NAME)
    assert len(combined_rows) == 2
    assert tuple(combined_rows[0].keys()) == MANIFEST_FIELDNAMES
    val_json = load_json(out_dir / VALIDATION_REPORT_NAME)
    assert val_json["is_valid"] is True
    assert val_json["total_records"] == 2


@pytest.mark.skipif(not REAL_DATASET_ROOT.exists(), reason="Real FVC2004 B dataset not present")
def test_real_fvc2004_b_dataset_integrity() -> None:
    loader = FVCDatasetLoader(REAL_DATASET_ROOT)
    records, report = loader.load_all()

    assert report.is_valid()
    assert len(records) == 240
    assert report.unique_record_ids == 240
    assert report.unique_hashes == 240
    assert set(report.databases.keys()) == set(ALLOWED_DATABASES)

    expected_dims = {
        "DB1_B": {"640x480": 80},
        "DB2_B": {"328x364": 80},
        "DB3_B": {"300x480": 80},
    }
    for db_name, dims in expected_dims.items():
        summary = report.databases[db_name]
        assert summary.total_records == 80
        assert summary.readable_records == 80
        assert summary.num_identities == 10
        assert all(count == 8 for count in summary.impressions_per_identity.values())
        assert summary.image_dimensions == dims
        assert summary.modes == {"L": 80}
        assert summary.formats == {"TIFF": 80}
