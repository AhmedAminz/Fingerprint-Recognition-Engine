# Development Log

## M0 — Environment and Dataset Preparation (2026-12-22)

### Objective
Inspect the repository, Python environment, and downloaded FVC2004 B datasets; establish the project scaffold, lightweight storage helpers, reusable dataset loader, CSV/JSON manifests, unit/integration tests, dataset exploration notebook, and initial documentation.

### Key Findings During Inspection
- Repository contained only `README.md` on `main` (`260ab01`) and an untracked `data/raw/fvc2004/` directory.
- Archives on disk are `DB1_B.zip`, `DB2_B.zip`, `DB3_B.zip`, while extracted folders are named `DB1/`, `DB2/`, `DB3/` (all 80/80 files per database match their zip CRC with 0 mismatches).
- All 240 images are valid 8-bit grayscale TIFF files with 0 duplicates and 80/80 filename collisions across the three databases.
- Existing conda environment `ml_dl` (Python 3.12.15) provides `numpy`, `scipy`, `Pillow`, `pandas`, `matplotlib`, `scikit-learn`, `torch` (CUDA on Quadro P2000), `streamlit`, `pytest`, `ipykernel`, `nbformat`, and `reportlab`. `opencv-python` and `scikit-image` are not installed yet and will be added when M1 requires them.

### Decisions & Justifications
1. **Flexible folder aliases (`DB1` -> `DB1_B`):** Normalized provenance to canonical `DB{1,2,3}_B` names without renaming or touching raw directories.
2. **Strict composite IDs & scoped identity namespaces:** Enforced `<database_name>/<filename>` for records and `<database_name>/<finger_id>` for identities in both `src/data/` and `src/storage/`.
3. **Stdlib `csv`/`json` + `numpy.savez_compressed`:** Kept storage minimal with no SQL/ORM dependencies.
4. **Deferred `cv2`/`skimage` installation:** Kept M0 dependencies strictly limited to what M0 uses.
5. **No eager re-export of `src.data.manifest` in `src/data/__init__.py`:** Eliminated `runpy` `RuntimeWarning` when executing `python -m src.data.manifest`.
6. **Tracked tiny manifests (`~85 KB`), ignored raw data/archives:** Ensures reproducible metadata without polluting Git with images or zip files.

### Verification
- `python -m src.data.manifest` exited 0 (`is_valid=True`, 240 records, 0 warnings).
- `pytest` executed **42 tests**: **42 passed** in `0.52s`.
- `notebooks/01_dataset_exploration.ipynb` executed end-to-end via `jupyter_client` with 0 errors and saved outputs (`1162.3 KB`).

### Commits
- `90d954a` — `chore: add gitignore and initialize project structure`
- `8516897` — `feat(storage): add lightweight CSV, JSON, and NPZ storage module`
- `a8367b1` — `test(storage): add round-trip and composite ID path tests`
- `e86e9b1` — `feat(data): implement FVC2004 dataset discovery and validation loader`
- `556ec1e` — `feat(data): add CSV manifest and validation report generator`
- `91d89d2` — `chore(data): generate FVC2004 B dataset manifests and validation JSON`
- `e640e80` — `test(data): add identity parsing, loader, and manifest tests`
- `f7e58e1` — `feat(notebooks): add executed dataset exploration notebook`
- *(followed by this documentation commit)*

### Next Phase
**M1 — Shared Preprocessing Pipeline** (pending user approval).
