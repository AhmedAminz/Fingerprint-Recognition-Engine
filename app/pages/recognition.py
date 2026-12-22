"""Interactive Recognition page: 1:1 Verification & 1:N Identification."""

from __future__ import annotations

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from app.data_utils import (
    RAW_ROOT,
    get_default_threshold,
    get_gallery_templates,
    get_manifest_rows,
    get_matcher_config,
    get_preprocessing_config,
)
from src.classical import (
    extract_and_build_template,
    identify_probe,
    verify_identity,
)
from src.classical.visualization import (
    plot_matched_minutiae,
    plot_minutiae_overlay,
    plot_validation_comparison,
)
from src.preprocessing import (
    STAGE_ORDER,
    PreprocessingPipeline,
    load_cached_preprocessing,
)
from src.preprocessing.visualization import plot_pipeline_overview, plot_stage_detail

st.set_page_config(page_title="Recognition — Fingerprint Engine", page_icon="🔎", layout="wide")
st.title("Fingerprint Recognition (Classical Minutiae Engine)")
st.caption(
    "Runs the shared 8-stage preprocessing pipeline, Crossing Number extraction & validation, "
    "and geometric matching against predefined FVC2004 B galleries. Similarity scores are uncalibrated."
)

# Sidebar controls
with st.sidebar:
    st.header("Configuration")
    db_name = st.selectbox("Database Namespace", ["DB1_B", "DB2_B", "DB3_B"], index=2)
    gallery_tpls = get_gallery_templates(db_name, gallery_impressions=(1, 2, 3, 4))
    identities = sorted({t.identity_id for t in gallery_tpls})
    st.caption(f"Predefined gallery: impressions 1–4 ({len(identities)} identities, {len(gallery_tpls)} templates)")

    rec_mode = st.radio("Recognition Mode", ["Verification (1:1)", "Identification (1:N)"])
    id_mode = "open_set"
    claimed_id = identities[0]
    if rec_mode == "Verification (1:1)":
        claimed_id = st.selectbox("Claimed Identity", identities)
    else:
        id_mode_label = st.radio("Identification Setting", ["Open-set (allows Unknown)", "Closed-set (top-1 forced)"])
        id_mode = "open_set" if id_mode_label.startswith("Open-set") else "closed_set"

    default_method, base_matcher_cfg = get_matcher_config()
    method_options = ["hough_alignment", "ransac_edge", "baseline_centroid"]
    matcher_method = st.selectbox(
        "Classical Matcher",
        method_options,
        index=method_options.index(default_method),
    )
    aggregation = st.selectbox("Multi-Template Aggregation", ["max", "mean", "top_2_mean"], index=0)

    default_thr = get_default_threshold(db_name, protocol="forward_1to4_5to8")
    threshold = st.slider(
        "Decision Threshold (uncalibrated)",
        min_value=0.0,
        max_value=1.0,
        value=float(np.clip(default_thr, 0.0, 1.0)),
        step=0.01,
        help=f"Defaults to M5 gallery-calibrated threshold ({default_thr:.3f}) for {db_name}.",
    )

# Probe selection: upload OR choose predefined FVC2004 B sample (no enrollment!)
st.subheader("1. Select Probe Fingerprint")
src_col1, src_col2 = st.columns([1, 1])
with src_col1:
    probe_source = st.radio(
        "Probe Input Source",
        ["Predefined FVC2004 B sample (impressions 5–8)", "Upload probe image"],
        horizontal=True,
    )

probe_array: np.ndarray | None = None
probe_record_id: str | None = None
probe_true_id: str | None = None

if probe_source.startswith("Upload"):
    uploaded = st.file_uploader(
        "Upload a grayscale or RGB fingerprint image",
        type=["tif", "tiff", "png", "bmp", "jpg", "jpeg"],
    )
    if uploaded is not None:
        raw_bytes = uploaded.read()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            probe_array = np.asarray(img.convert("L"), dtype=np.uint8)
        probe_record_id = f"{db_name}/uploaded_{uploaded.name}"
else:
    rows = [
        r
        for r in get_manifest_rows()
        if r["database_name"] == db_name and int(r["impression_id"]) in (5, 6, 7, 8)
    ]
    row_map = {r["record_id"]: r for r in rows}
    chosen_rid = st.selectbox("Sample Probe", sorted(row_map.keys()))
    chosen_row = row_map[chosen_rid]
    img_path = RAW_ROOT / chosen_row["relative_path"]
    with Image.open(img_path) as img:
        probe_array = np.asarray(img.convert("L"), dtype=np.uint8)
    probe_record_id = chosen_rid
    probe_true_id = chosen_row["identity_id"]

with src_col2:
    if probe_array is not None:
        st.caption(f"Probe: `{probe_record_id}` | shape={probe_array.shape[1]}×{probe_array.shape[0]}")

run_clicked = st.button("Run Recognition Pipeline", type="primary", disabled=(probe_array is None))

if run_clicked and probe_array is not None and probe_record_id is not None:
    with st.spinner("Running shared preprocessing, CN extraction, validation, and matching..."):
        prep_cfg = get_preprocessing_config()
        pipeline = PreprocessingPipeline(prep_cfg)
        prep_res = pipeline.process(
            probe_array,
            record_id=probe_record_id,
            database_name=db_name,
        )
        probe_tpl, ext_res, val_res = extract_and_build_template(
            skeleton=prep_res.skeleton,
            roi_mask=prep_res.roi_mask,
            orientation_field=prep_res.orientation,
            coherence_map=prep_res.orientation_coherence,
            record_id=probe_record_id,
            identity_id=probe_true_id or f"{db_name}/uploaded",
            database_name=db_name,
        )
        if rec_mode == "Verification (1:1)":
            rec_res = verify_identity(
                probe=probe_tpl,
                claimed_identity=claimed_id,
                gallery_templates=gallery_tpls,
                threshold=threshold,
                matcher_config=base_matcher_cfg,
                matcher_method=matcher_method,
                aggregation=aggregation,  # type: ignore[arg-type]
            )
        else:
            rec_res = identify_probe(
                probe=probe_tpl,
                gallery_templates=gallery_tpls,
                mode=id_mode,  # type: ignore[arg-type]
                threshold=(threshold if id_mode == "open_set" else None),
                matcher_config=base_matcher_cfg,
                matcher_method=matcher_method,
                aggregation=aggregation,  # type: ignore[arg-type]
            )

        st.session_state["last_run"] = {
            "db_name": db_name,
            "rec_mode": rec_mode,
            "id_mode": id_mode,
            "probe_record_id": probe_record_id,
            "probe_true_id": probe_true_id,
            "prep_res": prep_res,
            "probe_tpl": probe_tpl,
            "ext_res": ext_res,
            "val_res": val_res,
            "rec_res": rec_res,
            "matcher_method": matcher_method,
            "gallery_map": {t.template_id: t for t in gallery_tpls},
        }

if "last_run" in st.session_state:
    run = st.session_state["last_run"]
    prep_res = run["prep_res"]
    probe_tpl = run["probe_tpl"]
    ext_res = run["ext_res"]
    val_res = run["val_res"]
    rec_res = run["rec_res"]

    tab_res, tab_prep, tab_min = st.tabs(
        ["Recognition Result", "Shared Preprocessing Inspection", "Minutiae Extraction & Validation"]
    )

    with tab_res:
        st.subheader("Recognition Output")
        m1, m2, m3, m4 = st.columns(4)
        if run["rec_mode"] == "Verification (1:1)":
            decision_text = "ACCEPTED" if rec_res.accepted else "REJECTED"
            if rec_res.accepted:
                st.success(f"Verification Decision: **{decision_text}** for claimed identity `{rec_res.claimed_identity}`")
            else:
                st.error(f"Verification Decision: **{decision_text}** for claimed identity `{rec_res.claimed_identity}`")
            m1.metric("Similarity Score", f"{rec_res.similarity_score:.4f}")
            m2.metric("Threshold", f"{rec_res.threshold:.4f}")
            m3.metric("Matched Minutiae (Best)", rec_res.best_match.num_matched if rec_res.best_match else 0)
            m4.metric("Match Time", f"{rec_res.elapsed_ms:.1f} ms")
            st.caption("Similarity scores are uncalibrated geometric values in [0, 1], not probabilities.")

            if run["probe_true_id"]:
                is_gen = run["probe_true_id"] == rec_res.claimed_identity
                st.caption(f"Ground truth (predefined sample): `{run['probe_true_id']}` ({'Genuine claim' if is_gen else 'Impostor claim'})")

            st.markdown("#### Per-Template Enrolled Scores")
            st.dataframe(pd.DataFrame(list(rec_res.template_scores)), hide_index=True, use_container_width=True)
            best_match = rec_res.best_match
        else:
            if rec_res.is_unknown:
                st.warning(f"Identification Decision: **Unknown** (best score `{rec_res.best_score:.4f}` < threshold `{rec_res.threshold:.4f}`)")
            else:
                st.success(f"Identified Identity: **{rec_res.predicted_identity}** (score `{rec_res.best_score:.4f}`)")
            m1.metric("Predicted Identity", rec_res.predicted_identity)
            m2.metric("Best Score", f"{rec_res.best_score:.4f}")
            m3.metric("Threshold", "N/A (closed-set)" if rec_res.threshold is None else f"{rec_res.threshold:.4f}")
            m4.metric("Search Time", f"{rec_res.elapsed_ms:.1f} ms")
            st.caption("Similarity scores are uncalibrated geometric values in [0, 1], not probabilities.")

            if run["probe_true_id"]:
                st.caption(f"Ground truth (predefined sample): `{run['probe_true_id']}`")

            st.markdown("#### Ranked Candidate Identities")
            cand_rows = [c.to_summary_dict() for c in rec_res.candidates]
            st.dataframe(pd.DataFrame(cand_rows), hide_index=True, use_container_width=True)
            best_match = rec_res.candidates[0].best_match if rec_res.candidates else None

        if best_match is not None and best_match.gallery_id in run["gallery_map"]:
            st.markdown("#### Matched Minutiae Correspondences (Best Gallery Template)")
            g_tpl = run["gallery_map"][best_match.gallery_id]
            try:
                g_arrs, _ = load_cached_preprocessing(g_tpl.template_id, cache_dir=PROJECT_ROOT / "data" / "processed")
                g_bg = g_arrs["grayscale"]
            except Exception:  # noqa: BLE001
                g_bg = np.full((g_tpl.image_height, g_tpl.image_width), 35, dtype=np.uint8)
            fig_match = plot_matched_minutiae(
                prep_res.grayscale,
                g_bg,
                probe_tpl,
                g_tpl,
                best_match,
            )
            st.pyplot(fig_match, use_container_width=True)
            plt.close(fig_match)

        with st.expander("Processing Time Breakdown"):
            timing_df = pd.DataFrame(
                [
                    {"Stage": "Shared Preprocessing (8 stages)", "Time (ms)": round(prep_res.total_time_ms, 2)},
                    {"Stage": "CN Minutiae Extraction", "Time (ms)": round(ext_res.elapsed_ms, 2)},
                    {"Stage": "Minutiae Validation", "Time (ms)": round(val_res.elapsed_ms, 2)},
                    {"Stage": "Matching / Search", "Time (ms)": round(rec_res.elapsed_ms, 2)},
                ]
            )
            st.dataframe(timing_df, hide_index=True, use_container_width=True)

    with tab_prep:
        st.subheader("Shared Preprocessing Pipeline Visualization")
        view_mode = st.radio(
            "Visualization Mode",
            ["Pipeline overview", "Detailed inspection"],
            horizontal=True,
        )
        if view_mode == "Pipeline overview":
            fig_ov = plot_pipeline_overview(prep_res, figsize=(14, 7.6))
            st.pyplot(fig_ov, use_container_width=True)
            plt.close(fig_ov)
        else:
            stage_name = st.selectbox("Select Stage", list(STAGE_ORDER))
            stage = prep_res.get_stage(stage_name)
            left, right = st.columns([1.2, 1.0])
            with left:
                fig_det = plot_stage_detail(prep_res, stage_name, figsize=(5.8, 5.8))
                st.pyplot(fig_det, use_container_width=True)
                plt.close(fig_det)
            with right:
                st.markdown(f"### {stage.title}")
                st.markdown(f"**Algorithm:** {stage.algorithm}")
                st.markdown(f"**Processing time:** `{stage.elapsed_ms:.2f} ms`")
                st.write(stage.description)
                st.markdown("**Parameters:**")
                st.json(stage.parameters)
                st.markdown("**Output Metadata:**")
                st.json(stage.metadata)

    with tab_min:
        st.subheader("Minutiae Extraction & Validation Visualization")
        fig_val = plot_validation_comparison(
            prep_res.skeleton,
            prep_res.roi_mask,
            ext_res.candidates,
            val_res,
            record_id=run["probe_record_id"],
        )
        st.pyplot(fig_val, use_container_width=True)
        plt.close(fig_val)

        min_view = st.radio(
            "Overlay View",
            ["Combined validated", "Validated ridge endings only", "Validated bifurcations only", "Raw CN candidates"],
            horizontal=True,
        )
        if min_view == "Combined validated":
            shown = val_res.validated
        elif min_view == "Validated ridge endings only":
            shown = [m for m in val_res.validated if m.minutiae_type == "ending"]
        elif min_view == "Validated bifurcations only":
            shown = [m for m in val_res.validated if m.minutiae_type == "bifurcation"]
        else:
            shown = ext_res.candidates

        col_img, col_stats = st.columns([1.15, 1.0])
        with col_img:
            fig_ov_m = plot_minutiae_overlay(
                prep_res.skeleton * 255,
                shown,
                title=f"{min_view} ({len(shown)})",
                roi_mask=prep_res.roi_mask,
                figsize=(5.6, 5.6),
            )
            st.pyplot(fig_ov_m, use_container_width=True)
            plt.close(fig_ov_m)
        with col_stats:
            st.metric("Raw CN Candidates", len(ext_res.candidates))
            st.metric("Validated Minutiae", len(val_res.validated))
            st.metric("Rejected Candidates", len(val_res.rejected))
            st.markdown("**Rejection Counts by Rule**")
            st.json(val_res.rejection_counts)
            st.markdown("**CN Histogram (All Foreground Skeleton Pixels)**")
            st.json({str(k): int(v) for k, v in ext_res.cn_counts.items()})
else:
    st.info("Choose a probe fingerprint and click **Run Recognition Pipeline** to inspect all stages and results.")
