"""Shared data-loading and caching helpers for the Streamlit application."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable regardless of where `streamlit run` is invoked.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st

from src.classical import FingerprintTemplate, MatcherConfig, load_database_templates
from src.preprocessing import PreprocessingConfig, load_config
from src.storage import load_csv, load_json, load_npz

MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "fvc2004_manifest.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "manifests" / "dataset_validation.json"
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "fvc2004"
CACHE_DIR = PROJECT_ROOT / "data" / "processed"
TEMPLATES_DIR = PROJECT_ROOT / "data" / "templates"
CONFIGS_DIR = PROJECT_ROOT / "experiments" / "configs"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"


@st.cache_data
def get_validation_report() -> dict[str, Any]:
    return load_json(VALIDATION_PATH)


@st.cache_data
def get_manifest_rows() -> list[dict[str, str]]:
    return load_csv(MANIFEST_PATH)


@st.cache_data
def get_preprocessing_config() -> PreprocessingConfig:
    return load_config(CONFIGS_DIR / "preprocessing_default.json")


@st.cache_data
def get_matcher_config() -> tuple[str, MatcherConfig]:
    blob = load_json(CONFIGS_DIR / "matcher_default.json")
    return str(blob["default_method"]), MatcherConfig(**blob["matcher"])


@st.cache_data
def get_gallery_templates(
    database_name: str,
    gallery_impressions: tuple[int, ...] = (1, 2, 3, 4),
) -> list[FingerprintTemplate]:
    all_tpls = load_database_templates(
        database_name=database_name,
        templates_dir=TEMPLATES_DIR,
        config_name="cn_hwj_v1",
    )
    return [
        t
        for t in all_tpls
        if int(t.template_id.split("_")[-1].split(".")[0]) in gallery_impressions
    ]


@st.cache_data
def get_classical_score_blob(database_name: str) -> dict[str, Any]:
    npz = load_npz(RESULTS_DIR / f"classical_scores_{database_name}.npz")
    return {
        "score_matrix": npz["score_matrix"],
        "identity_ids": [str(x) for x in npz["identity_ids"].tolist()],
        "impression_ids": [int(x) for x in npz["impression_ids"].tolist()],
        "pair_times_ms": npz["pair_times_ms"],
    }


@st.cache_data
def get_classical_eval_summary() -> dict[str, Any]:
    return load_json(RESULTS_DIR / "m5_classical_evaluation.json")


@st.cache_data
def get_default_threshold(database_name: str, protocol: str = "forward_1to4_5to8") -> float:
    """Return the validation-calibrated pairwise threshold stored by M5."""
    data = get_classical_eval_summary()
    cal = data["databases"][database_name]["protocols"][protocol]["verification_aggregated"][
        "calibrated_operating_point"
    ]
    return float(cal["threshold"])


@st.cache_data
def get_m6_ablation_rows() -> list[dict[str, str]]:
    return load_csv(RESULTS_DIR / "m6_db3_ablation.csv")


@st.cache_data
def get_m6_comparison_rows() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    enh = load_csv(RESULTS_DIR / "m6_matched_fold_comparison.csv")
    skel = load_csv(RESULTS_DIR / "m6_skeleton_vs_classical.csv")
    return enh, skel


@st.cache_data
def get_siamese_summary() -> dict[str, Any]:
    return load_json(RESULTS_DIR / "m6_deep_learning_summary.json")


@st.cache_data
def get_npz_blob(filename: str) -> dict[str, np.ndarray]:
    return load_npz(RESULTS_DIR / filename)
