"""Unit tests for lightweight filesystem storage utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.storage import (
    composite_id_to_path,
    load_csv,
    load_json,
    load_npz,
    save_csv,
    save_json,
    save_npz,
    validate_composite_id,
)


def test_validate_composite_id_accepts_valid() -> None:
    assert validate_composite_id("DB1_B/101_1.tif") == ("DB1_B", "101_1.tif")
    assert validate_composite_id("DB3_B/110_8.tif") == ("DB3_B", "110_8.tif")


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        "101_1.tif",
        "DB1_B/sub/101_1.tif",
        "DB1_B/",
        "/101_1.tif",
        "../101_1.tif",
        "DB1_B/..",
        "DB1_B\\101_1.tif",
    ],
)
def test_validate_composite_id_rejects_invalid(bad_id: str) -> None:
    with pytest.raises(ValueError):
        validate_composite_id(bad_id)


def test_composite_id_to_path_isolates_databases(tmp_path: Path) -> None:
    p1 = composite_id_to_path(tmp_path, "DB1_B/101_1.tif", suffix=".npz")
    p2 = composite_id_to_path(tmp_path, "DB2_B/101_1.tif", suffix=".npz")
    p3 = composite_id_to_path(tmp_path, "DB3_B/101_1.tif", suffix=".npz")
    assert len({p1, p2, p3}) == 3
    assert p1 == (tmp_path / "DB1_B" / "101_1.npz").resolve()
    assert p2 == (tmp_path / "DB2_B" / "101_1.npz").resolve()
    assert p3 == (tmp_path / "DB3_B" / "101_1.npz").resolve()


def test_composite_id_to_path_preserves_filename_without_suffix(tmp_path: Path) -> None:
    p = composite_id_to_path(tmp_path, "DB1_B/101_1.tif")
    assert p == (tmp_path / "DB1_B" / "101_1.tif").resolve()


def test_csv_round_trip(tmp_path: Path) -> None:
    rows = [
        {"record_id": "DB1_B/101_1.tif", "finger_id": "101", "impression": 1},
        {"record_id": "DB2_B/101_1.tif", "finger_id": "101", "impression": 1},
    ]
    out = save_csv(rows, tmp_path / "nested" / "manifest.csv")
    loaded = load_csv(out)
    assert len(loaded) == 2
    assert loaded[0]["record_id"] == "DB1_B/101_1.tif"
    assert loaded[1]["record_id"] == "DB2_B/101_1.tif"
    assert loaded[0]["impression"] == "1"


def test_save_csv_empty_without_fieldnames_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_csv([], tmp_path / "empty.csv")


def test_json_round_trip(tmp_path: Path) -> None:
    payload = {"database": "DB1_B", "count": 80, "valid": True}
    out = save_json(payload, tmp_path / "meta.json")
    assert load_json(out) == payload


def test_npz_round_trip(tmp_path: Path) -> None:
    arrays = {
        "image": np.arange(12, dtype=np.uint8).reshape(3, 4),
        "coords": np.array([[1.5, 2.5], [3.0, 4.0]], dtype=np.float32),
    }
    out = save_npz(arrays, tmp_path / "sample.npz")
    loaded = load_npz(out)
    assert set(loaded.keys()) == {"image", "coords"}
    np.testing.assert_array_equal(loaded["image"], arrays["image"])
    np.testing.assert_array_equal(loaded["coords"], arrays["coords"])
