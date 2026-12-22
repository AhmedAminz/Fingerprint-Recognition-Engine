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

## M2-E1 — Full 240-Template CN Extraction & Multi-Rule Validation
- **Date:** 2026-12-22
- **Config:** `experiments/configs/minutiae_default.json` (`cn_hwj_v1`, consuming `default_hwj_v1` skeletons).
- **Outputs:** `experiments/results/m2_minutiae_metrics.csv`, `experiments/results/m2_minutiae_summary.json`, 240 per-impression templates under `data/templates/cn_hwj_v1/` (gitignored).
- **Results:**
  - Mean validated minutiae per template: `39.35` (`DB1_B`), `39.36` (`DB2_B`), `53.94` (`DB3_B`).
  - Retention rate from raw CN candidates: `30.61%` (`DB1_B`), `30.91%` (`DB2_B`), `36.94%` (`DB3_B`).
  - Minimum validated minutiae: `10` (`DB1_B`), `4` (`DB2_B`), `30` (`DB3_B`).
  - Dominant rejection reason: `roi_border` (`16,728` total across 240 images), followed by `spur` (`1,520`) and `low_coherence` (`1,100`).
  - Mean extract + validate runtime: `68.7 ms` (`DB1_B`), `27.8 ms` (`DB2_B`), `35.1 ms` (`DB3_B`).
- **Notebook artifacts:** `notebooks/04_minutiae_extraction.ipynb` and `notebooks/05_minutiae_validation.ipynb`.

## M3-E1 — Classical Matcher Comparison on Balanced FVC2004 B Pairs
- **Date:** 2026-12-22
- **Protocol:** Gallery = impressions `1–4`, Probe = impressions `5–8`; 160 genuine + 160 sampled impostor pairs per DB (`seed=42`).
- **Config:** `experiments/configs/matcher_default.json` (`hough_alignment`, `require_same_type=true`).
- **Outputs:** `experiments/results/m3_matcher_comparison.{csv,json}`, `experiments/results/m3_balanced_pair_scores.csv`.
- **Exploratory ROC-AUC (mean ms/pair):**
  - `DB1_B`: `centroid=0.6611` (`0.2 ms`), `hough_soft=0.8269` (`11.2 ms`), `hough_strict=0.8561` (`10.3 ms`), `ransac_soft=0.8598` (`182.4 ms`).
  - `DB2_B`: `centroid=0.5676` (`0.2 ms`), `hough_soft=0.7977` (`11.7 ms`), `hough_strict=0.8009` (`9.5 ms`), `ransac_soft=0.7721` (`161.0 ms`).
  - `DB3_B`: `centroid=0.6590` (`0.3 ms`), `hough_soft=0.8954` (`17.8 ms`), `hough_strict=0.8887` (`16.3 ms`), `ransac_soft=0.9311` (`335.5 ms`).
- **Decision:** Selected `hough_alignment` with `require_same_type=true` as default (strongest speed-accuracy balance; **15×–20× faster** than `ransac_edge`).
- **Notebook artifact:** `notebooks/06_matching_experiments.ipynb`.

## M5-E1 — Full 80×80 Classical Verification & Identification Evaluation
- **Date:** 2026-12-22
- **Engine:** Classical `hough_alignment` (`require_same_type=true`, `experiments/configs/matcher_default.json`).
- **Protocols:** Forward (`1–4 → 5–8`) and reversed (`5–8 → 1–4`), leakage-free gallery-calibrated validation thresholds, 5-fold rotating leave-2-out open-set identification.
- **Outputs:** `experiments/results/classical_scores_{DB1_B,DB2_B,DB3_B}.npz`, `experiments/results/m5_classical_evaluation.{csv,json}` (`m5_classical_evaluation_summary.csv`).
- **Results (aggregated `max` EER / AUC / Rank-1):**
  - `DB1_B`: Forward `7.78%` / `0.9677` / `90.0%`; Reversed `10.28%` / `0.9477` / `85.0%`.
  - `DB2_B`: Forward `14.44%` / `0.9518` / `80.0%`; Reversed `15.56%` / `0.9378` / `80.0%`.
  - `DB3_B`: Forward `7.50%` / `0.9871` / `92.5%`; Reversed `3.89%` / `0.9952` / `97.5%`.
- **Key finding:** Multi-template `max` cuts EER by 2×–5× over single-pair matching (`20.0%–27.5%`); 1:1-calibrated thresholds leave open-set FPIR elevated (`5%–70%`) under 1:N max-over-gallery scoring.
- **Notebook artifacts:** `notebooks/07_verification_evaluation.ipynb` and `notebooks/08_identification_evaluation.ipynb`.

## M6-E1 — Siamese CNN Ablation, 3-DB Identity-Disjoint CV & Cross-DB Transfer
- **Date:** 2026-12-22
- **Hardware:** NVIDIA Quadro P2000 GPU (`torch 2.6.0+cu124`).
- **Configs:** `experiments/configs/siamese_default.json` (`enhanced`), `experiments/configs/siamese_skeleton_best.json` (`skeleton`).
- **Outputs:** `experiments/results/m6_db3_ablation.csv`, `m6_matched_fold_comparison.csv`, `m6_skeleton_vs_classical.csv`, `m6_deep_learning_summary.json`, unseen-test `.npz` matrices.
- **DB3_B Ablation (pair AUC / EER):** `skeleton_contrastive_cosine` `0.9476 / 11.88%` > `enhanced_triplet_cosine` `0.8799 / 17.50%` > `enhanced_contrastive_euclidean` `0.8669 / 23.12%` > `enhanced_contrastive_cosine` `0.8601 / 21.88%` > `normalized_contrastive_cosine` `0.7591 / 30.00%`.
- **Follow-up 3-DB validation:** `skeleton` beat `enhanced` on all 3 databases (`DB1_B`: `0.770 → 0.832`, `DB2_B`: `0.647 → 0.681`, `DB3_B`: `0.825 → 0.948` pair AUC). Classical minutiae still led overall in multi-template AUC and Rank-1 (`87.5%–97.5%` vs `37.5%–85.0%`).
- **Cross-DB zero-shot (`DB1_B+DB2_B → DB3_B`, `enhanced`):** `pair AUC = 0.7167`, `EER = 34.17%`, `Rank-1 = 42.5%`.
- **Notebook artifacts:** `notebooks/09_deep_learning_experiments.ipynb` and `notebooks/10_classical_vs_deep_learning.ipynb`.
