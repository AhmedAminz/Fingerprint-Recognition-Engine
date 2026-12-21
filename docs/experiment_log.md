# Experiment Log

## M1-E1 — ROI Segmentation Threshold Scale Calibration
- **Date:** 2026-12-22
- **Scope:** All 240 FVC2004 B images (`DB1_B`, `DB2_B`, `DB3_B`), stages 1–3.
- **Finding:** With `target_variance = 100.0` (`global std = 10.0`), the initial `min_std_threshold = 6.0` exceeded `std_threshold_ratio * p90_std` for ratios `0.10–0.30`, making the ratio ineffective and collapsing `DB2_B` ROI coverage to as low as `1.5%`.
- **Change:** Lowered `min_std_threshold` to `1.0` and set `std_threshold_ratio = 0.30` (commit `672ac9d`).
- **Outcome:** Adaptive coverage restored across all three sensors; `DB1_B` mean `21.41%`, `DB2_B` mean `53.69%`, `DB3_B` mean `50.74%`.

## M1-E2 — Full 240-Image Baseline Shared Preprocessing Run
- **Date:** 2026-12-22
- **Config:** `experiments/configs/preprocessing_default.json` (`default_hwj_v1`).
- **Outputs:** `experiments/results/m1_preprocessing_metrics.csv`, `experiments/results/m1_preprocessing_summary.json`, cached NPZ/JSON in `data/processed/default_hwj_v1/` (gitignored).
- **Results:**
  - `240 / 240` skeletons converged (mean `6.34–6.85` Zhang-Suen iterations).
  - Valid x-signature frequency ratio: `0.95` (`DB1_B`), `0.91` (`DB2_B`), `0.95` (`DB3_B`).
  - Median ridge wavelength: `9.18 px` (`DB1_B`), `9.40 px` (`DB2_B`), `8.43 px` (`DB3_B`).
  - Ridge occupancy inside ROI: `49.76%` (`DB1_B`), `49.19%` (`DB2_B`), `50.46%` (`DB3_B`).
  - Mean runtime/image: `514.36 ms` (`DB1_B`), `257.48 ms` (`DB2_B`), `361.84 ms` (`DB3_B`).
- **Notebook artifacts:** `notebooks/02_preprocessing_experiments.ipynb` and `notebooks/03_preprocessing_visualization.ipynb`.
