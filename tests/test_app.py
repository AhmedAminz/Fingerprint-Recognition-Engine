"""Headless smoke tests for all Streamlit application pages."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"


@pytest.mark.skipif(not (RESULTS_DIR / "m5_classical_evaluation.json").exists(), reason="M5 outputs not present")
def test_home_page_renders_without_error() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Fingerprint Recognition System" in at.title[0].value
    assert len(at.dataframe) >= 2


@pytest.mark.skipif(not Path("data/templates/cn_hwj_v1").exists(), reason="Saved M2 templates not present")
def test_recognition_page_runs_end_to_end() -> None:
    at = AppTest.from_file(str(APP_DIR / "pages" / "recognition.py"), default_timeout=60)
    at.run()
    assert not at.exception
    # Click "Run Recognition Pipeline" on default DB3_B sample probe
    run_btn = next(b for b in at.button if "Run Recognition" in b.label)
    run_btn.click()
    at.run()
    assert not at.exception
    assert "last_run" in at.session_state
    assert len(at.tabs) == 3


@pytest.mark.skipif(not (RESULTS_DIR / "classical_scores_DB1_B.npz").exists(), reason="M5 score matrices not present")
def test_evaluation_page_renders_all_tabs() -> None:
    at = AppTest.from_file(str(APP_DIR / "pages" / "evaluation.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
    assert len(at.dataframe) >= 4
