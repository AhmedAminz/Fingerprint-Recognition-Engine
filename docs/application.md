# Streamlit Application (`app/`)

> **Status:** Milestone **M7** completed. Zero recognition logic lives inside `app/`; all pages call reusable modules from `src/` and display real measured outputs from `experiments/results/` and `data/manifests/`.

## 1. How to Launch

```bash
conda activate ml_dl
streamlit run app/Home.py
```

## 2. Pages & Features

| File | Purpose |
| --- | --- |
| `app/data_utils.py` | Cached (`@st.cache_data`) loaders for manifests, configs, predefined galleries, M5 score matrices, and M6 comparison outputs. |
| `app/Home.py` | Project overview, live dataset validation summary (`dataset_validation.json`), and forward-split classical baseline table. |
| `app/pages/recognition.py` | Interactive **1:1 Verification** and **1:N Identification** (open-set with `Unknown` rejection or closed-set). Accepts an uploaded probe image or predefined FVC2004 B impression (`5–8`). |
| `app/pages/evaluation.py` | Live evaluation dashboard with separate **Verification (1:1)**, **Identification (1:N)**, and **Classical vs Deep Learning** tabs, dataset/protocol/aggregation controls, and **CSV export** buttons. |

### Preprocessing Visualization (`pages/recognition.py`)
- **Pipeline overview:** 2×4 grid displaying all 8 shared preprocessing stages (`plot_pipeline_overview`).
- **Detailed inspection:** Interactive stage selector showing the stage image (`plot_stage_detail`), algorithm name, description, parameters JSON, elapsed time (ms), and computed output metadata JSON.

### Minutiae Visualization (`pages/recognition.py`)
- 4-panel validation breakdown (skeleton, raw CN candidates, validated minutiae, rejected by rule).
- Switchable overlay: combined validated, ridge endings only, bifurcations only, or raw CN candidates, plus CN histogram and per-rule rejection counts.

### Evaluation Dashboard (`pages/evaluation.py`)
- **Verification:** ROC, DET (probit scale), FAR vs FRR / EER intersection, pairwise genuine/impostor score distributions, and CSV download.
- **Identification:** Closed-set CMC (with Rank-5 small-gallery baseline note), open-set FPIR vs FNIR (5-fold leave-2-out), 1:N search latency chart, and CSV download.
- **Classical vs Deep Learning:** Matched 5-identity unseen-fold comparison table (`classical_hough_strict`, `siamese_enhanced_contrastive`, `siamese_skeleton_contrastive`), `DB3_B` ablation table, and `DB3_B` zero-shot cross-DB ROC & latency plots — each with CSV export.

## 3. Scope Constraints Honored
- **No manual enrollment, identity creation, or registration workflow** exists anywhere in the app.
- Live recognition on `pages/recognition.py` runs the classical engine directly from `src/`; deep learning model weights (`.pt`/`.pth`) are intentionally excluded from Git, so Siamese CNN results are surfaced from the reproducible saved M6 experiment matrices in `pages/evaluation.py`.

## 4. Verification
Headless Streamlit smoke tests in `tests/test_app.py` execute all three pages (including clicking **Run Recognition Pipeline** end-to-end) via `streamlit.testing.v1.AppTest`.

```bash
pytest tests/test_app.py
```
