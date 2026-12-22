# System Architecture

> **Status:** Milestones **M0–M7** completed. Only **M8** (final validation & universal PDF report) remains.

## High-Level Design

The system uses two independent recognition engines—a classical minutiae-based engine and a PyTorch Siamese CNN engine—sharing a single preprocessing pipeline and a common evaluation framework.

```mermaid
flowchart TD
    Raw["FVC2004 B Raw Images (DB1_B, DB2_B, DB3_B)"] --> Loader["src/data/ (M0 - Implemented)"]
    Loader --> Manifests["data/manifests/ CSV & JSON (M0 - Implemented)"]
    Loader --> Storage["src/storage/ CSV, JSON, NPZ (M0 - Implemented)"]
    Loader --> Prep["src/preprocessing/ Shared 8-Stage Pipeline (M1 - Implemented)"]
    Prep --> Minutiae["src/classical/ CN Extraction, Validation & Templates (M2 - Implemented)"]
    Minutiae --> Matcher["src/classical/matching.py Baseline, Hough & RANSAC (M3 - Implemented)"]
    Matcher --> Modes["src/classical/recognition.py 1:1 & 1:N Modes (M4 - Implemented)"]
    Prep --> DL["src/deep_learning/ Siamese CNN (M6 - Implemented)"]
    Modes --> Eval["src/evaluation/ Metrics, Protocols & Plots (M5 - Implemented)"]
    DL --> Eval
    Modes --> App["app/ Streamlit UI (M7 - Implemented)"]
    DL --> App
    Eval --> App
```

## Implemented Modules (M0–M7)

| Module | Responsibility |
| --- | --- |
| `src/data/models.py` | Frozen dataclasses (`DatasetRecord`, `DatabaseSummary`, `DatasetValidationReport`) and canonical `MANIFEST_FIELDNAMES`. |
| `src/data/loader.py` | `FVCDatasetLoader`: discovers `DB1_B`/`DB2_B`/`DB3_B` (accepting `DB1`/`DB2`/`DB3` folder aliases, excluding `DB4` and `A` subsets), parses `<finger>_<impression>`, validates readability via Pillow, computes SHA-256 hashes, and detects duplicates. |
| `src/data/manifest.py` | CLI and API (`generate_manifests`, `load_manifest`) that exports per-database CSV manifests, a combined manifest, and `dataset_validation.json`. |
| `src/storage/io.py` | Lightweight filesystem persistence (`save_csv`/`load_csv`, `save_json`/`load_json`, `save_npz`/`load_npz`) plus `validate_composite_id` and `composite_id_to_path` to isolate database namespaces and block path traversal. |
| `src/preprocessing/config.py` | Immutable configuration dataclasses for all 8 preprocessing stages (`to_dict` / `from_dict`). |
| `src/preprocessing/models.py` | `STAGE_ORDER`, `StageOutput`, and `PreprocessingResult` preserving every intermediate array, timing, and diagnostic. |
| `src/preprocessing/normalization.py` | Stages 1–3: grayscale loading, Hong-Wan-Jain normalization, and polarity-invariant block-std ROI segmentation. |
| `src/preprocessing/ridge_features.py` | Stages 4–5: squared-gradient orientation/coherence field and oriented x-signature ridge frequency estimation. |
| `src/preprocessing/enhancement.py` | Stages 6–8: single-FFT quantized Gabor filter bank, binarization (`gabor_zero` / `adaptive_mean`), and vectorized Zhang-Suen thinning. |
| `src/preprocessing/pipeline.py` | `PreprocessingPipeline` orchestrator plus composite-ID NPZ/JSON cache and config helpers. |
| `src/preprocessing/visualization.py` | Reusable Matplotlib renderers (`render_stage_on_axis`, `plot_pipeline_overview`, `plot_stage_detail`). |
| `src/classical/models.py` | `Minutia`, `ExtractionConfig`, `ValidationConfig`, `ExtractionResult`, `ValidationResult`, and `FingerprintTemplate`. |
| `src/classical/minutiae_extraction.py` | Vectorized Rutovitz Crossing Number extractor with branch-traced directed orientations and quality scoring. |
| `src/classical/minutiae_validation.py` | 8-rule false-minutiae validator recording per-reason rejection diagnostics. |
| `src/classical/templates.py` | Template builder and composite-ID JSON persistence (`save_template`, `load_template`, `load_database_templates`). |
| `src/classical/visualization.py` | Minutiae overlay, 4-panel validation comparison, and matched-correspondence renderers. |
| `src/classical/matching_models.py` | `RigidTransform`, `MatcherConfig`, `MatchPair`, and `MatchResult`. |
| `src/classical/matching.py` | Baseline centroid, Hough-voting + Kabsch SVD, and edge-seeded RANSAC matchers behind `match_templates`. |
| `src/classical/recognition_models.py` | `VerificationResult`, `IdentityCandidate`, `IdentificationResult`, and `UNKNOWN_IDENTITY`. |
| `src/classical/recognition.py` | 1:1 verification and closed/open-set 1:N identification with multi-template aggregation and namespace guards. |
| `src/evaluation/verification.py` | Engine-agnostic FAR/FRR sweep, linear-interpolation EER, ROC-AUC, TAR@FAR, and validation calibration. |
| `src/evaluation/identification.py` | Closed-set Rank-1/Rank-5/CMC (with small-gallery baseline note) and open-set FPIR/FNIR metrics. |
| `src/evaluation/protocols.py` | Leakage-free forward/reversed FVC2004 B split evaluator and rotating leave-2-out open-set protocol. |
| `src/evaluation/plots.py` | Reusable ROC, DET, FAR/FRR/EER, score distribution, CMC, open-set, and timing plots. |
| `src/deep_learning/models.py` | Compact shared-weight `SiameseNetwork`, `ContrastiveLoss`, `TripletLoss`, and similarity metrics. |
| `src/deep_learning/datasets.py` | Shared-preprocessing formatter (`enhanced`/`normalized`/`skeleton`), identity-disjoint splitter, pair & triplet datasets. |
| `src/deep_learning/training.py` | Reproducible GPU/CPU trainer with strict train/val identity-leakage guard. |
| `src/deep_learning/inference.py` | Embedding extraction, similarity matrices, and 1:1 / 1:N embedding recognition helpers. |
| `app/Home.py`, `app/data_utils.py`, `app/pages/{recognition,evaluation}.py` | Multi-page Streamlit UI invoking `src/` modules and saved experiment artifacts (no manual enrollment). |

## Namespace Isolation Strategy

Because `101_1.tif` through `110_8.tif` exist identically across all three FVC2004 B databases:

- Every image is uniquely identified by **`record_id = "<database_name>/<filename>"`** (e.g., `DB1_B/101_1.tif`).
- Every finger identity is scoped by **`identity_id = "<database_name>/<finger_id>"`** (e.g., `DB1_B/101`).
- Persisted per-image artifacts map through `composite_id_to_path(base_dir, record_id, suffix=...)` into `<base_dir>/<database_name>/<stem><suffix>`.

## Storage Decision

No SQL database or ORM is used. Plain filesystem directories hold raw images, manifests (CSV), metadata/configs (JSON), and future templates/cached arrays (NPZ/JSON).

## Runtime Environment

- **Conda environment:** `ml_dl` (`/home/amin/miniconda3/envs/ml_dl`)
- **Python:** 3.12.15
- **Key preinstalled packages (verified):** `numpy 2.5.2`, `scipy 1.18.1`, `Pillow 12.3.0`, `pandas 3.0.6`, `matplotlib 3.11.2`, `scikit-learn 1.9.1`, `torch 2.6.0+cu124` (CUDA device: Quadro P2000), `streamlit 1.66.1`, `pytest 9.1.1`, `ipykernel 7.4.0`, `nbformat 5.11.1`, `reportlab 5.1.0`.
- **Optional external libraries:** The shared preprocessing pipeline (M1) is implemented in pure NumPy/SciPy/Pillow with no dependency on `opencv-python` or `scikit-image`.
