"""Evaluation Dashboard page: Verification, Identification, and Engine Comparison."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.data_utils import (
    get_classical_score_blob,
    get_m6_ablation_rows,
    get_m6_comparison_rows,
    get_npz_blob,
    get_siamese_summary,
)
from src.evaluation import evaluate_score_matrix_protocol
from src.evaluation.plots import (
    plot_cmc_curve,
    plot_det_curve,
    plot_far_frr_eer,
    plot_open_set_curve,
    plot_roc_curve,
    plot_score_distributions,
    plot_timing_comparison,
)

st.set_page_config(page_title="Evaluation — Fingerprint Engine", page_icon="📊", layout="wide")
st.title("Evaluation Dashboard")
st.caption(
    "All metrics and curves are computed directly from saved experiment score matrices "
    "under `experiments/results/` using `src/evaluation/`."
)

with st.sidebar:
    st.header("Evaluation Controls")
    selected_dbs = st.multiselect(
        "Databases",
        ["DB1_B", "DB2_B", "DB3_B"],
        default=["DB1_B", "DB2_B", "DB3_B"],
    )
    protocol_label = st.radio(
        "Impression Split Protocol",
        ["Forward (Gallery 1–4, Probe 5–8)", "Reversed (Gallery 5–8, Probe 1–4)"],
    )
    if protocol_label.startswith("Forward"):
        gal_imps, prb_imps = (1, 2, 3, 4), (5, 6, 7, 8)
    else:
        gal_imps, prb_imps = (5, 6, 7, 8), (1, 2, 3, 4)

    aggregation = st.selectbox("Multi-Template Aggregation", ["max", "mean", "top_2_mean"], index=0)
    score_level = st.radio("Verification Score Level", ["Aggregated (multi-template)", "Pairwise (1-vs-1)"])

if not selected_dbs:
    st.warning("Select at least one database from the sidebar.")
    st.stop()

# Compute live evaluations from saved 80x80 classical score matrices
evals: dict[str, dict] = {}
pair_times: dict[str, float] = {}
search_times: dict[str, float] = {}
score_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

for db in selected_dbs:
    blob = get_classical_score_blob(db)
    mat = blob["score_matrix"]
    idents = blob["identity_ids"]
    imps = blob["impression_ids"]
    mean_ms = float(np.mean(blob["pair_times_ms"]))
    pair_times[db] = mean_ms
    ev = evaluate_score_matrix_protocol(
        mat,
        identity_ids=idents,
        impression_ids=imps,
        gallery_imps=gal_imps,
        probe_imps=prb_imps,
        aggregation=aggregation,  # type: ignore[arg-type]
        mean_pair_time_ms=mean_ms,
    )
    evals[db] = ev
    search_times[db] = ev["closed_set"].mean_search_time_ms or 0.0

    gal_idx = [i for i, k in enumerate(imps) if k in gal_imps]
    prb_idx = [i for i, k in enumerate(imps) if k in prb_imps]
    gen = np.array([mat[r, c] for r in prb_idx for c in gal_idx if idents[r] == idents[c]])
    imp = np.array([mat[r, c] for r in prb_idx for c in gal_idx if idents[r] != idents[c]])
    score_pairs[db] = (gen, imp)

tab_ver, tab_id, tab_cmp = st.tabs(
    ["Verification (1:1)", "Identification (1:N)", "Classical vs Deep Learning"]
)

with tab_ver:
    st.subheader("Verification Evaluation — Classical Engine (`hough_alignment`, `require_same_type=true`)")
    key = "verification_aggregated" if score_level.startswith("Aggregated") else "verification_pairwise"
    ver_map = {db: evals[db][key] for db in selected_dbs}

    ver_rows = []
    for db in selected_dbs:
        vm = ver_map[db]
        ver_rows.append(
            {
                "Database": db,
                "Protocol": f"{gal_imps[0]}-{gal_imps[-1]} -> {prb_imps[0]}-{prb_imps[-1]}",
                "Level": "aggregated" if key == "verification_aggregated" else "pairwise",
                "Aggregation": aggregation,
                "EER (%)": round(vm.eer * 100.0, 2),
                "ROC-AUC": round(vm.roc_auc, 4),
                "Val Threshold": round(vm.calibrated_threshold or 0.0, 4),
                "Test FAR @ Val (%)": round((vm.far_at_calibrated or 0.0) * 100.0, 2),
                "Test FRR @ Val (%)": round((vm.frr_at_calibrated or 0.0) * 100.0, 2),
                "TAR @ FAR=5% (%)": round(vm.tar_at_far["tar_at_far_0.05"] * 100.0, 2),
                "Mean Time (ms)": round(vm.mean_time_ms or 0.0, 2),
            }
        )
    ver_df = pd.DataFrame(ver_rows)
    st.dataframe(ver_df, hide_index=True, use_container_width=True)
    st.download_button(
        "Export Verification Metrics (CSV)",
        data=ver_df.to_csv(index=False).encode("utf-8"),
        file_name="verification_metrics.csv",
        mime="text/csv",
    )

    c1, c2 = st.columns(2)
    with c1:
        f_roc = plot_roc_curve(ver_map, title=f"ROC Curve ({score_level})")
        st.pyplot(f_roc, use_container_width=True)
        plt.close(f_roc)
    with c2:
        f_det = plot_det_curve(ver_map, title=f"DET Curve ({score_level})")
        st.pyplot(f_det, use_container_width=True)
        plt.close(f_det)

    detail_db = st.selectbox("Inspect FAR/FRR & Score Distributions for Database", selected_dbs, key="ver_detail_db")
    c3, c4 = st.columns(2)
    with c3:
        f_eer = plot_far_frr_eer(ver_map[detail_db], title=f"{detail_db} — FAR vs FRR & EER ({score_level})")
        st.pyplot(f_eer, use_container_width=True)
        plt.close(f_eer)
    with c4:
        gen, imp = score_pairs[detail_db]
        f_dist = plot_score_distributions(
            gen,
            imp,
            threshold=evals[detail_db]["verification_pairwise"].calibrated_threshold,
            title=f"{detail_db} — Pairwise Score Distributions",
        )
        st.pyplot(f_dist, use_container_width=True)
        plt.close(f_dist)

with tab_id:
    st.subheader("Identification Evaluation — Closed-Set CMC & Open-Set FPIR/FNIR")
    st.caption(
        "Open-set curves use rotating 5-fold leave-2-identities-out (8 enrolled, 2 unknown per fold). "
        "With only 10 identities per database, random guessing already yields **Rank-5 = 50.0%**."
    )

    id_rows = []
    for db in selected_dbs:
        cs = evals[db]["closed_set"]
        os_m = evals[db]["open_set"]
        id_rows.append(
            {
                "Database": db,
                "Protocol": f"{gal_imps[0]}-{gal_imps[-1]} -> {prb_imps[0]}-{prb_imps[-1]}",
                "Aggregation": aggregation,
                "Rank-1 (%)": round(cs.rank1 * 100.0, 2),
                "Rank-5* (%)": round(cs.rank5 * 100.0, 2),
                "Open FPIR @ Val (%)": round((os_m.fpir_at_calibrated or 0.0) * 100.0, 2),
                "Open FNIR @ Val (%)": round((os_m.fnir_at_calibrated or 0.0) * 100.0, 2),
                "Mean 1:N Search (ms)": round(cs.mean_search_time_ms or 0.0, 1),
            }
        )
    id_df = pd.DataFrame(id_rows)
    st.dataframe(id_df, hide_index=True, use_container_width=True)
    st.download_button(
        "Export Identification Metrics (CSV)",
        data=id_df.to_csv(index=False).encode("utf-8"),
        file_name="identification_metrics.csv",
        mime="text/csv",
    )

    c1, c2 = st.columns(2)
    with c1:
        f_cmc = plot_cmc_curve({db: evals[db]["closed_set"] for db in selected_dbs}, title="CMC Curve (Closed-Set, N=10)")
        st.pyplot(f_cmc, use_container_width=True)
        plt.close(f_cmc)
    with c2:
        f_os = plot_open_set_curve({db: evals[db]["open_set"] for db in selected_dbs}, title="Open-Set FPIR vs FNIR (5-Fold Leave-2-Out)")
        st.pyplot(f_os, use_container_width=True)
        plt.close(f_os)

    f_time = plot_timing_comparison(
        selected_dbs,
        [search_times[db] for db in selected_dbs],
        ylabel="Mean 1:N Search Time (ms)",
        title="Classical 1:N Search Latency per Probe (40 Gallery Templates)",
    )
    st.pyplot(f_time, use_container_width=True)
    plt.close(f_time)

with tab_cmp:
    st.subheader("Classical Minutiae vs PyTorch Siamese CNN (Unseen Identities)")
    st.caption(
        "All deep learning metrics below come from strict identity-disjoint folds (zero identity leakage). "
        "FVC2004 B has only 10 identities per database (5 train IDs per within-DB fold)."
    )

    enh_rows, skel_rows = get_m6_comparison_rows()
    enh_df = pd.DataFrame(enh_rows)
    skel_df = pd.DataFrame(skel_rows)
    skel_only = skel_df[skel_df["engine"] == "siamese_skeleton_contrastive"]
    comp_df = pd.concat([enh_df, skel_only], ignore_index=True)
    for col in ["pair_eer_pct", "pair_auc", "agg_eer_pct", "agg_auc", "rank1_pct", "time_ms"]:
        comp_df[col] = comp_df[col].astype(float)

    mean_comp = (
        comp_df.groupby(["database_name", "engine"])[
            ["pair_eer_pct", "pair_auc", "agg_eer_pct", "agg_auc", "rank1_pct", "time_ms"]
        ]
        .mean()
        .round(3)
        .reset_index()
    )
    st.dataframe(mean_comp, hide_index=True, use_container_width=True)
    st.download_button(
        "Export Classical vs Siamese Comparison (CSV)",
        data=mean_comp.to_csv(index=False).encode("utf-8"),
        file_name="classical_vs_siamese_comparison.csv",
        mime="text/csv",
    )

    st.markdown("#### `DB3_B` Siamese Ablation (Shared Inputs, Losses & Metrics)")
    ab_df = pd.DataFrame(get_m6_ablation_rows())
    st.dataframe(ab_df, hide_index=True, use_container_width=True)
    st.download_button(
        "Export DB3_B Ablation (CSV)",
        data=ab_df.to_csv(index=False).encode("utf-8"),
        file_name="m6_db3_ablation.csv",
        mime="text/csv",
    )

    st.markdown("#### Full 10-Identity `DB3_B`: Classical vs Zero-Shot Cross-DB Siamese CNN")
    cl_blob = get_classical_score_blob("DB3_B")
    dl_blob = get_npz_blob("siamese_crossdb_DB1DB2_to_DB3.npz")
    dl_summary = get_siamese_summary()["cross_db_DB1DB2_to_DB3"]

    cl_ev = evaluate_score_matrix_protocol(
        cl_blob["score_matrix"],
        cl_blob["identity_ids"],
        cl_blob["impression_ids"],
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        "max",
        float(np.mean(cl_blob["pair_times_ms"])),
    )
    dl_ev = evaluate_score_matrix_protocol(
        dl_blob["score_matrix"],
        [str(x) for x in dl_blob["identity_ids"].tolist()],
        [int(x) for x in dl_blob["impression_ids"].tolist()],
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        "max",
        float(dl_summary["infer_ms_per_img"]),
    )

    c1, c2 = st.columns(2)
    with c1:
        f_r = plot_roc_curve(
            {
                "Classical (Hough Strict)": cl_ev["verification_aggregated"],
                "Siamese (DB1+DB2 → DB3)": dl_ev["verification_aggregated"],
            },
            title="DB3_B Aggregated (max) ROC",
        )
        st.pyplot(f_r, use_container_width=True)
        plt.close(f_r)
    with c2:
        f_t2 = plot_timing_comparison(
            ["Classical (pair match)", "Siamese (GPU encode/img)"],
            [float(np.mean(cl_blob["pair_times_ms"])), float(dl_summary["infer_ms_per_img"])],
            ylabel="Latency (ms)",
            title="DB3_B Engine Latency (Excl. Preprocessing)",
        )
        st.pyplot(f_t2, use_container_width=True)
        plt.close(f_t2)
