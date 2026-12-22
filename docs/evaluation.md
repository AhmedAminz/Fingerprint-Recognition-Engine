# Evaluation Framework (`src/evaluation/`)

> **Status:** Milestone **M5** completed. Engine-agnostic framework ready to evaluate both the classical engine (reported below) and the upcoming deep learning engine (M6).

## 1. Modules

| Module | Responsibility |
| --- | --- |
| `src/evaluation/verification.py` | Threshold sweeping (`sweep_far_frr`), linear-interpolation EER (`compute_eer`), `ROC-AUC`, `TAR@FAR` (`0.01, 0.05, 0.10`), distribution summaries, validation calibration (`calibrate_eer_threshold`), and `evaluate_verification`. |
| `src/evaluation/identification.py` | Closed-set `Rank-1`, `Rank-5` (with random-baseline note), full `CMC` curve, and open-set `FPIR` / `FNIR` curves (`compute_open_set_metrics`). |
| `src/evaluation/protocols.py` | Leakage-free evaluator (`evaluate_score_matrix_protocol`) running forward (`1–4 → 5–8`) and reversed (`5–8 → 1–4`) splits plus 5-fold rotating leave-2-identities-out open-set evaluation on any square similarity matrix. |
| `src/evaluation/plots.py` | Reusable Matplotlib figures: ROC, DET (probit scale), FAR/FRR/EER intersection, genuine/impostor score distributions, CMC, open-set FPIR/FNIR, and timing bar chart. |

## 2. Leakage-Free Calibration Protocol

- The three FVC2004 B databases (`DB1_B`, `DB2_B`, `DB3_B`) are evaluated strictly independently.
- **Pairwise verification:** Threshold is calibrated on **internal gallery-vs-gallery off-diagonal pairs** (`i != j`), never using test probes. Test `FAR`, `FRR`, and `TAR` are measured at that fixed validation threshold.
- **Aggregated verification (`max` over 4 impressions):** Threshold is calibrated via leave-one-out inside the gallery impressions only.
- **Open-set identification:** Rotating 5-fold **leave-2-identities-out** holds out 2 identities as *Unknown* probes in each fold (`8` enrolled identities per fold) so all 10 identities are evaluated symmetrically.

## 3. Full 80×80 Classical Baseline Results (`hough_alignment`, `require_same_type=true`)

Saved outputs:
- Score matrices: `experiments/results/classical_scores_{DB1_B,DB2_B,DB3_B}.npz` (`~27 KB` each)
- Summary CSV / JSON: `experiments/results/m5_classical_evaluation_summary.csv`, `experiments/results/m5_classical_evaluation.json`

| Database | Protocol | Pair EER | Pair AUC | Val Thr | Test FAR / FRR (@ val thr) | TAR@FAR=5% | Agg (`max`) EER | Agg (`max`) AUC | Rank-1 | Rank-5* | Open FPIR / FNIR (@ val thr) | Time/pair |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `DB1_B` | Forward `1–4→5–8` | `23.75%` | `0.8281` | `0.150` | `24.8% / 23.1%` | `35.0%` | `7.78%` | `0.9677` | `90.0%` | `100.0%` | `62.5% / 9.4%` | `8.2 ms` |
| `DB1_B` | Reversed `5–8→1–4` | `23.75%` | `0.8281` | `0.155` | `22.2% / 25.0%` | `35.0%` | `10.28%` | `0.9477` | `85.0%` | `95.0%` | `30.0% / 20.0%` | `8.2 ms` |
| `DB2_B` | Forward `1–4→5–8` | `27.50%` | `0.8093` | `0.149` | `26.4% / 29.4%` | `33.8%` | `14.44%` | `0.9518` | `80.0%` | `100.0%` | `47.5% / 26.9%` | `7.6 ms` |
| `DB2_B` | Reversed `5–8→1–4` | `27.50%` | `0.8093` | `0.142` | `30.9% / 23.8%` | `33.8%` | `15.56%` | `0.9378` | `80.0%` | `95.0%` | `70.0% / 17.5%` | `7.6 ms` |
| `DB3_B` | Forward `1–4→5–8` | `20.00%` | `0.8806` | `0.168` | `18.3% / 23.1%` | `51.3%` | `7.50%` | `0.9871` | `92.5%` | `100.0%` | `5.0% / 27.5%` | `14.4 ms` |
| `DB3_B` | Reversed `5–8→1–4` | `20.00%` | `0.8806` | `0.155` | `25.3% / 13.8%` | `51.3%` | `3.89%` | `0.9952` | `97.5%` | `100.0%` | `57.5% / 1.9%` | `14.4 ms` |

*\*Note: With `gallery_size = 10`, random guessing already achieves `Rank-5 = 50.0%`.*

## 4. Key Observations

1. **Multi-template aggregation (`max`)** strongly improves recognition: EER drops from `20.0%–27.5%` (single-pair) down to **`3.89%–15.56%`**, with **Rank-1 = `80.0%–97.5%`**.
2. **Open-set threshold shift:** Using a 1:1 EER-calibrated threshold for 1:N open-set search yields high FPIR (`30%–70%` on most splits) because taking `max` across 8 non-match gallery identities shifts the impostor tail upward. Open-set deployment requires a stricter threshold than 1:1 verification.
3. **Statistical power caveat:** Only 10 identities exist per database; these results quantify behavior on FVC2004 B only and do not generalize to large-scale populations.
4. **Symmetry note:** Because the classical 80×80 score matrix is symmetrized (`S[i,j] = S[j,i]`), pairwise forward and reversed splits evaluate the same unordered cross-split pairs, while multi-template aggregation and identification differ between splits.
