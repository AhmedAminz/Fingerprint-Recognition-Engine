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
**M2 — Minutiae Extraction & Validation** (completed below).

---

## M2 — Minutiae Extraction, Validation & Templates (2026-12-22)

### Objective
Implement Rutovitz Crossing Number (CN) minutiae extraction, directed branch-traced orientation estimation, targeted multi-rule false-minutiae validation, per-impression immutable templates with composite-ID persistence, visualizations, tests, notebooks `04` and `05`, and documentation.

### Note on Git Push
`git push origin main` for M1 commits failed with transient DNS error (`Could not resolve host: github.com`); will retry when connectivity is available.

### Decisions & Justifications
1. **Branch-traced directed orientations (`[0, 2π)`):** Resolves the `π` ambiguity of the axial orientation field for both endings (ridge trace) and bifurcations (stem opposite the closest-angle forked pair).
2. **8 surgical validation rules:** Kept rejection diagnostics per reason (`roi_border`, `spur`, `broken_ridge`, `small_component`, `low_coherence`, `crossing_artifact`, `same_type_cluster`, `image_border`) and avoided aggressive blanket distance pruning.
3. **One JSON template per impression:** Preserves multiple templates per identity without merging/averaging.

### Verification
- `pytest` (in `ml_dl`): **67 passed, 0 failed** in `3.83s` (7 new test functions in `tests/test_minutiae.py`).
- Extracted & saved **240/240** templates under `data/templates/cn_hwj_v1/` (gitignored).
- Executed `notebooks/04_minutiae_extraction.ipynb` and `notebooks/05_minutiae_validation.ipynb`.

### Commits
- `64909e0` — `feat(classical): add minutia, validation, and template data models`
- `af7a43f` — `feat(classical): implement Crossing Number minutiae extractor`
- `11e1456` — `feat(classical): implement multi-rule minutiae validation stage`
- `f66db5c` — `feat(classical): add template builder and composite-ID JSON storage`
- `264740a` — `feat(classical): add minutiae and validation visualization helpers`
- `df67373` — `test(classical): add CN extraction, validation, and template tests`
- `e1cdc27` — `chore(experiments): save M2 minutiae config, 240-template metrics, and summary`
- *(followed by notebooks `04`–`05` and this documentation commit)*

### Next Phase
**M3 — Classical Matching Algorithm** (completed below).

---

## M3 — Classical Matching Algorithm (2026-12-22)

### Objective
Implement a translation-only baseline matcher alongside robust rotation-aware geometric matchers (Hough transform voting + Kabsch SVD refinement, and edge-seeded RANSAC + Kabsch SVD refinement), add correspondence visualizations, test transform recovery, benchmark on balanced FVC2004 B pairs, execute notebook `06`, and document findings.

### Push Status
`git push origin main` succeeded (`71fd756..0c0ee50`), publishing all M1 and M2 commits to GitHub.

### Decisions & Justifications
1. **Hough-bin voting + Kabsch SVD as default:** Achieved `0.8561` (`DB1_B`), `0.8009` (`DB2_B`), and `0.8887` (`DB3_B`) ROC-AUC with `require_same_type=true` at only `9.5–16.3 ms/pair` — **15×–20× faster** than `ransac_edge`.
2. **Kept `ransac_edge` as comparison baseline:** Reached `0.9311` on `DB3_B` and `0.8598` on `DB1_B` (`161–336 ms/pair`).
3. **Strict 1-to-1 greedy assignment & uncalibrated score warning:** Scores remain explicitly labeled as uncalibrated geometric similarity values in `[0, 1]`.

### Verification
- `pytest` (in `ml_dl`): **74 passed, 0 failed** in `3.61s` (7 new tests in `tests/test_matching.py`).
- Executed `notebooks/06_matching_experiments.ipynb` end-to-end with 0 errors.

### Commits
- `1243166` — `feat(matching): add matcher config, rigid transform, and MatchResult models`
- `b9536bc` — `feat(matching): implement baseline, Hough-voting, and edge-seeded RANSAC matchers`
- `e8221b1` — `feat(matching): add correspondence visualization and export matchers`
- `84c3568` — `test(matching): add transform-recovery, type-mode, and real-pair tests`
- `5c2e865` — `chore(experiments): save M3 matcher comparison config and results`
- `ec7941c` — `feat(notebooks): add executed classical matching experiments notebook`
- *(followed by this documentation commit)*

### Next Phase
**M4 — Recognition Modes (Verification & Identification)** (completed below).

---

## M4 — Recognition Modes (2026-12-22)

### Objective
Implement 1:1 verification (multi-template aggregation) and 1:N identification (both closed-set and open-set with `"Unknown"` rejection) strictly over predefined single-database FVC2004 B galleries with no manual enrollment/registration.

### Push Status
`git push origin main` succeeded (`0c0ee50..2e411ef`), publishing all M3 commits to GitHub.

### Decisions & Justifications
1. **Strict namespace enforcement:** `group_gallery_by_identity`, `verify_identity`, and `identify_probe` reject mixed-database galleries or cross-database probe claims.
2. **Multi-template aggregation:** Default `"max"` matches standard FVC multi-impression verification; `"mean"` and `"top_2_mean"` are configurable.
3. **No manual enrollment:** Only read-only FVC2004 B galleries are supported.

### Verification
- `pytest` (in `ml_dl`): **79 passed, 0 failed** in `4.65s` (5 new test functions in `tests/test_recognition.py`).

### Commits
- `775a699` — `feat(recognition): add verification and identification result models`
- `d01dd95` — `feat(recognition): implement 1:1 verification and closed/open-set 1:N identification`
- `5e38fa3` — `test(recognition): add verification, identification, and namespace tests`
- *(followed by this documentation commit)*

### Next Phase
**M5 — Evaluation Framework** (completed below).

---

## M5 — Evaluation Framework (2026-12-22)

### Objective
Build an engine-agnostic verification and identification evaluation framework with numerical EER interpolation, leakage-free validation-to-test threshold calibration, rotating open-set FPIR/FNIR evaluation, reusable plots, full 80×80 classical score matrices, executed notebooks `07` and `08`, tests, and documentation.

### Note on Git Push
`git push origin main` for M4 hit a transient DNS error (`Could not resolve host: github.com`); will retry below.

### Decisions & Justifications
1. **Leakage-free gallery calibration:** Internal gallery-vs-gallery off-diagonal comparisons calibrate the threshold without touching test probes.
2. **Stored full 80×80 score matrices (`~27 KB` each):** Enables exact reproducible forward/reversed splits, open-set folds, and reuse in M7 Streamlit & M8 reporting.
3. **5-fold leave-2-identities-out open-set protocol:** Evaluates Unknown rejection symmetrically across all 10 identities per database.

### Verification
- `pytest` (in `ml_dl`): **85 passed, 0 failed** in `5.31s` (6 new controlled-case tests in `tests/test_evaluation.py`).
- Executed `notebooks/07_verification_evaluation.ipynb` and `notebooks/08_identification_evaluation.ipynb` with 0 errors.

### Commits
- `784eede` — `feat(evaluation): add verification metrics with numerical EER interpolation`
- `434c8b5` — `feat(evaluation): add closed-set CMC and open-set FPIR/FNIR metrics`
- `1100b3d` — `feat(evaluation): add leakage-free FVC2004 B protocols and evaluation plots`
- `b40f9b3` — `test(evaluation): validate EER interpolation, CMC, open-set, and plots`
- `77b299b` — `chore(experiments): save full 80x80 classical score matrices and M5 metrics`
- `99c6dbb` — `feat(notebooks): add executed verification and identification evaluation notebooks`
- *(followed by this documentation commit)*

### Next Phase
**M6 — Deep Learning Engine (PyTorch Siamese CNN)** (completed below).

---

## M6 — Deep Learning Engine (2026-12-22)

### Objective
Implement a compact shared-weight PyTorch Siamese CNN consuming exclusively shared M1 preprocessing outputs, enforce strict identity-level train/test separation, compare input representations (`enhanced`, `normalized`, `skeleton`), losses (`contrastive`, `triplet`), and similarity metrics (`cosine`, `euclidean`), benchmark against the classical engine on matched unseen folds, execute notebooks `09` and `10`, and document findings.

### Decisions & Justifications
1. **Shared preprocessing inputs + ROI framing only:** No separate DL enhancement pipeline.
2. **2-fold identity-disjoint CV (`{101–105} ↔ {106–110}`):** Ensures every identity is evaluated strictly out-of-sample with zero identity leakage.
3. **3-DB follow-up on `skeleton`:** After `skeleton` outperformed `enhanced` on `DB3_B` (`0.9476` vs `0.8601`), we ran `skeleton` across `DB1_B` and `DB2_B` too — confirming consistent improvement on all 3 databases.

### Verification
- `pytest` (in `ml_dl`): **90 passed, 0 failed** in `8.00s` (5 new test functions in `tests/test_deep_learning.py`).
- Executed `notebooks/09_deep_learning_experiments.ipynb` and `notebooks/10_classical_vs_deep_learning.ipynb` with 0 errors.

### Commits
- `caf96eb` — `feat(deep_learning): add Siamese CNN backbone and metric-learning losses`
- `1cefd02` — `feat(deep_learning): add shared-preprocessing dataset and pair/triplet samplers`
- `31f5fae` — `feat(deep_learning): add reproducible trainer and embedding inference helpers`
- `c3b0a04` — `test(deep_learning): add Siamese model, loss, leakage-guard, and integration tests`
- `8c55820` — `chore(experiments): save M6 Siamese ablation, skeleton CV, and cross-DB results`
- `50c8afc` — `feat(notebooks): add executed deep learning and comparison notebooks`
- *(followed by this documentation commit)*

### Next Phase
**M7 — Streamlit Application** (completed below).

---

## M7 — Streamlit Application (2026-12-23)

### Objective
Deliver an interactive multi-page Streamlit application (`app/Home.py`, `app/pages/recognition.py`, `app/pages/evaluation.py`) calling strictly `src/` modules and real saved experiment outputs, with no manual enrollment/registration workflow and headless smoke tests.

### Push Status
`git push origin main` succeeded (`6e9cd93..7ffbe77`), publishing all M6 commits to GitHub.

### Decisions & Justifications
1. **Session-state caching for recognition runs:** Lets users switch preprocessing detailed-inspection stages and minutiae overlays without recomputing matching.
2. **Real validation-calibrated default threshold:** Loaded dynamically from `m5_classical_evaluation.json` (never hardcoded).
3. **No `.pt` weights dependency in UI:** Classical runs live end-to-end; Siamese CNN results are surfaced from reproducible saved M6 `.npz` matrices and CSV summaries.
4. **Fixed `AppTest` relative path handling (`5888c93`):** Resolved `APP_DIR` relative to `tests/test_app.py`.

### Verification
- `pytest tests/test_app.py` (in `ml_dl`): **3 passed, 0 failed** in `8.33s` (all 93 project tests passing across M0–M7).

### Commits
- `f425c92` — `feat(app): add Streamlit home page with live dataset summary`
- `d0accd7` — `feat(app): add interactive recognition page with stage and minutiae inspection`
- `bcb5a56` — `feat(app): add evaluation dashboard with live curves and CSV export`
- `5888c93` — `test(app): add headless Streamlit smoke tests for all pages`
- *(followed by this documentation commit)*

### Next Phase
**M8 — Final Validation & Universal Project Report** (completed below).

---

## M8 — Final Validation & Universal Project Report (2026-12-23)

### Objective
Perform full end-to-end validation, update `requirements.txt` to match the final verified stack, generate reproducible high-DPI figures directly from saved artifacts, author the 25-section consolidated Markdown report (`docs/PROJECT_REPORT.md`), and compile a professionally formatted PDF (`docs/Fingerprint_Recognition_System_Report.pdf`).

### Push Status
`git push origin main` succeeded (`7ffbe77..25d840e`), publishing all M7 commits to GitHub.

### Verification
- Full test suite (`pytest` in `ml_dl`): **93 passed, 0 failed** in `14.40s`.
- All **10/10 Jupyter notebooks** executed cleanly with saved outputs.
- `python -m src.evaluation.build_report` generated **15 real high-DPI PNG figures** and compiled a **13-page A4 PDF** (`4.0 MB`).

### Commits
- `314afa8` — `chore: update requirements.txt for complete verified stack`
- *(followed by `build_report.py`, report assets/markdown/PDF, and this final docs commit)*

### Project Status
**All milestones M0–M8 complete.**
