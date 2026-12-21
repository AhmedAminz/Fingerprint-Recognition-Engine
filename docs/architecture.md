# System Architecture

> **Status:** Milestone **M0** (Environment & Dataset Preparation) completed. Components marked *Planned* have directory placeholders only and are not yet implemented.

## High-Level Design

The system uses two independent recognition engines—a classical minutiae-based engine and a PyTorch Siamese CNN engine—sharing a single preprocessing pipeline and a common evaluation framework.

```mermaid
flowchart TD
    Raw["FVC2004 B Raw Images (DB1_B, DB2_B, DB3_B)"] --> Loader["src/data/ (M0 - Implemented)"]
    Loader --> Manifests["data/manifests/ CSV & JSON (M0 - Implemented)"]
    Loader --> Storage["src/storage/ CSV, JSON, NPZ (M0 - Implemented)"]
    Loader --> Prep["src/preprocessing/ Shared Pipeline (Planned: M1)"]
    Prep --> Classical["src/classical/ Minutiae & Matching (Planned: M2-M4)"]
    Prep --> DL["src/deep_learning/ Siamese CNN (Planned: M6)"]
    Classical --> Eval["src/evaluation/ Metrics & Curves (Planned: M5)"]
    DL --> Eval
    Classical --> App["app/ Streamlit UI (Planned: M7)"]
    DL --> App
    Eval --> App
```

## Implemented Modules (M0)

| Module | Responsibility |
| --- | --- |
| `src/data/models.py` | Frozen dataclasses (`DatasetRecord`, `DatabaseSummary`, `DatasetValidationReport`) and canonical `MANIFEST_FIELDNAMES`. |
| `src/data/loader.py` | `FVCDatasetLoader`: discovers `DB1_B`/`DB2_B`/`DB3_B` (accepting `DB1`/`DB2`/`DB3` folder aliases, excluding `DB4` and `A` subsets), parses `<finger>_<impression>`, validates readability via Pillow, computes SHA-256 hashes, and detects duplicates. |
| `src/data/manifest.py` | CLI and API (`generate_manifests`, `load_manifest`) that exports per-database CSV manifests, a combined manifest, and `dataset_validation.json`. |
| `src/storage/io.py` | Lightweight filesystem persistence (`save_csv`/`load_csv`, `save_json`/`load_json`, `save_npz`/`load_npz`) plus `validate_composite_id` and `composite_id_to_path` to isolate database namespaces and block path traversal. |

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
- **Not yet installed (needed in later milestones):** `opencv-python` and `scikit-image` (will be installed when M1 preprocessing requires them).
