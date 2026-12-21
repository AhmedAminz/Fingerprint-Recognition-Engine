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
**M1 — Shared Preprocessing Pipeline** (completed below).

---

## M1 — Shared Preprocessing Pipeline (2026-12-22)

### Objective
Implement the modular, configurable 8-stage shared preprocessing pipeline (`src/preprocessing/`) used by both the classical and deep learning engines, validate it on synthetic and real FVC2004 B data, cache all 240 preprocessed outputs, execute notebooks `02` and `03`, and document findings.

### Key Decisions & Engineering Fixes
1. **Pure NumPy/SciPy implementation:** Avoided adding `opencv-python` or `scikit-image` so every stage remains fully transparent and free of NumPy 2.5 ABI conflicts with `torch 2.6.0+cu124`.
2. **Precomputed 2-D `rfft2` Gabor bank:** Achieved `4.5×–7×` speedup over repeated `scipy.ndimage.convolve` with `corr = 1.000000` equivalence on masked inputs.
3. **ROI threshold scale calibration (`672ac9d`):** Fixed `min_std_threshold` from `6.0` to `1.0` (with `std_threshold_ratio = 0.30`) after a 240-image sweep revealed the floor dominated the normalized `std = 10.0` scale and collapsed `DB2_B` ROIs as low as `1.5%`.
4. **Full 240-image NPZ caching:** Persisted outputs under `data/processed/default_hwj_v1/<DB>/<stem>.*` (gitignored) and tracked compact summary metrics in `experiments/results/m1_preprocessing_{metrics.csv,summary.json}`.

### Verification
- `pytest` (in `ml_dl`): **60 passed, 0 failed** in `2.26s` (18 new tests in `tests/test_preprocessing.py`).
- Full 240-image run: **240 / 240** skeletons converged (`DB1_B` 514 ms, `DB2_B` 257 ms, `DB3_B` 362 ms mean/image).
- Executed `notebooks/02_preprocessing_experiments.ipynb` and `notebooks/03_preprocessing_visualization.ipynb` with 0 errors.

### Commits
- `219b70c` — `feat(preprocessing): add pipeline config and structured stage output models`
- `862219c` — `feat(preprocessing): implement grayscale loading, normalization, and ROI segmentation`
- `a977dff` — `feat(preprocessing): implement ridge orientation and frequency estimation`
- `47fca52` — `feat(preprocessing): implement FFT-backed Gabor enhancement, binarization, and Zhang-Suen thinning`
- `4e46db8` — `feat(preprocessing): assemble shared 8-stage pipeline and NPZ caching`
- `6aa61de` — `feat(preprocessing): add pipeline overview and stage visualization utilities`
- `457352e` — `test(preprocessing): validate all 8 stages, polarity invariance, and caching`
- `672ac9d` — `fix(preprocessing): calibrate ROI threshold defaults to normalized std scale`
- `3890162` — `chore(experiments): save M1 240-image preprocessing metrics and summary`
- `8ec837c` — `feat(notebooks): add executed preprocessing experiments and visualization notebooks`
- *(followed by this documentation commit)*

### Next Phase
**M2 — Minutiae Extraction & Validation** (pending user approval).
