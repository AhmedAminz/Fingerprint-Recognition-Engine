"""Home page for the Fingerprint Recognition System Streamlit application."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.data_utils import get_classical_eval_summary, get_validation_report

st.set_page_config(
    page_title="Fingerprint Recognition Engine",
    page_icon="🔍",
    layout="wide",
)

st.title("Fingerprint Recognition System")
st.caption(
    "Classical minutiae-based recognition (Crossing Number + Hough Alignment) "
    "and PyTorch Siamese CNN comparison on FVC2004 B subsets."
)

st.markdown(
    """
### System Overview
This interactive application exposes the reusable modules inside `src/` without duplicating any recognition logic:

- **Recognition** (`pages/recognition.py`): Upload a fingerprint probe (or select a predefined sample), run the shared 8-stage preprocessing pipeline, inspect every stage and minutiae overlay, and execute **1:1 Verification** or **1:N Identification** (closed-set / open-set with `Unknown` rejection).
- **Evaluation** (`pages/evaluation.py`): Explore real verification and identification metrics, **ROC / DET / EER / Score Distributions / CMC / Open-Set FPIR–FNIR / Timing** curves, compare classical vs Siamese CNN results on identical unseen folds, and export numerical tables to CSV.
"""
)

st.info(
    "Manual enrollment and identity registration are intentionally excluded. "
    "All galleries come strictly from predefined FVC2004 B subsets (`DB1_B`, `DB2_B`, `DB3_B`) "
    "with isolated composite identifiers (`<database_name>/<filename>`)."
)

st.subheader("Dataset Status (Loaded from `data/manifests/dataset_validation.json`)")
try:
    report = get_validation_report()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Images", report["total_records"])
    c2.metric("Readable", f"{report['readable_records']} / {report['total_records']}")
    c3.metric("Unique Composite IDs", report["unique_record_ids"])
    c4.metric("Integrity Valid", "Yes" if report["is_valid"] else "No")

    db_rows = []
    for db_name, info in report["databases"].items():
        db_rows.append(
            {
                "Database": db_name,
                "Source Dir": info["source_dir"],
                "Images": info["total_records"],
                "Identities": info["num_identities"],
                "Dimensions": ", ".join(info["image_dimensions"].keys()),
                "Mode": ", ".join(info["modes"].keys()),
                "Duplicate Hashes": len(info["duplicate_hashes"]),
            }
        )
    st.dataframe(pd.DataFrame(db_rows), hide_index=True, use_container_width=True)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load dataset validation report: {exc}")

st.subheader("Classical Baseline Snapshot (Forward Split: Gallery 1–4, Probe 5–8)")
try:
    eval_data = get_classical_eval_summary()
    snap_rows = []
    for db_name, info in eval_data["databases"].items():
        p = info["protocols"]["forward_1to4_5to8"]
        snap_rows.append(
            {
                "Database": db_name,
                "Pair EER (%)": p["verification_pairwise"]["eer_pct"],
                "Pair AUC": p["verification_pairwise"]["roc_auc"],
                "Agg (max) EER (%)": p["verification_aggregated"]["eer_pct"],
                "Agg (max) AUC": p["verification_aggregated"]["roc_auc"],
                "Rank-1 (%)": p["closed_set"]["rank1_pct"],
                "Rank-5* (%)": p["closed_set"]["rank5_pct"],
                "Mean Pair Time (ms)": info["mean_pair_time_ms"],
            }
        )
    st.dataframe(pd.DataFrame(snap_rows), hide_index=True, use_container_width=True)
    st.caption(
        "*Statistical caveat: each FVC2004 B database contains only 10 identities, "
        "so random guessing already yields Rank-5 = 50.0%."
    )
except Exception as exc:  # noqa: BLE001
    st.warning(f"Classical evaluation summary not available: {exc}")
