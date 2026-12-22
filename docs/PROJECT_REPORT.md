# Fingerprint Recognition System: Classical Minutiae-Based Recognition and Deep Learning Comparison

> **Status:** Complete Universal Project Report (**M0–M8**).  
> **Compiled PDF:** [Fingerprint_Recognition_System_Report.pdf](Fingerprint_Recognition_System_Report.pdf)  
> **Reproducible Generator:** `python -m src.evaluation.build_report`

---

## 1. Executive Summary

This project delivers a modular, reproducible, end-to-end **Fingerprint Recognition System** evaluated on the **FVC2004 B** subsets (`DB1_B`, `DB2_B`, `DB3_B`). Two independent recognition paradigms—a **classical minutiae-based engine** (Crossing Number + 8-rule validation + Hough-voting / Kabsch SVD) and a **PyTorch Siamese CNN** (metric-learning embeddings)—share a single 8-stage preprocessing pipeline and a common, leakage-free evaluation framework covering **1:1 Verification** and **1:N Closed/Open-Set Identification**.

- **Classical Engine (full 80×80 splits):** Multi-template `max` aggregation reduced EER from `20.0%–27.5%` (single-pair) to **`3.89%–15.56%`**, reaching **ROC-AUC `0.9378–0.9952`** and **Rank-1 `80.0%–97.5%`**.
- **Siamese CNN (strict identity-disjoint 2-fold CV, Quadro P2000 GPU):** Switching from shared `enhanced` inputs to shared **`skeleton`** inputs improved accuracy on **all three databases** (`DB3_B` pair AUC **`0.948`** vs `0.825`; `DB1_B` **`0.832`** vs `0.770`; `DB2_B` **`0.681`** vs `0.647`) with GPU encoding at **`0.48–0.51 ms/image`** (**16×–29× faster** than a classical pair match).
- **Overall Finding:** On small-N FVC2004 B datasets (`10` identities/DB), the classical minutiae engine delivers stronger overall multi-template verification and Rank-1 identification, needs zero training identities, and provides explicit geometric explainability.

---

## 2. Introduction and Problem Definition

Automatic fingerprint recognition resolves identity verification (1:1) and identification (1:N) from friction-ridge patterns. Real acquisitions exhibit background polarity differences, partial contact, translation, rotation, elastic skin deformation, and dry/wet contrast variations. This project provides a disciplined engineering and experimental comparison of classical geometric minutiae matching versus similarity-learning Siamese CNNs without leakage or unsupported generalization claims.

---

## 3. Project Objectives and Scope

- Implement **1:1 Verification** (with multi-template aggregation) and **1:N Identification** (closed-set & open-set with `Unknown` rejection).
- Restrict datasets exclusively to **FVC2004 B** (`DB1_B`, `DB2_B`, `DB3_B`); exclude `DB4` and `A` subsets.
- Enforce **one shared preprocessing pipeline** consumed by both recognition engines.
- Exclude manual enrollment, identity creation, and registration workflows; use only CSV/JSON/NPZ filesystem storage.
- Deliver **10 executed Jupyter notebooks**, an interactive **Streamlit application**, **93 automated tests**, continuous per-phase documentation, and this consolidated report.

---

## 4. System Architecture

![System Architecture](assets/report/00_architecture_diagram.png)

- `src/data/` — dataset discovery, validation, composite-ID records, manifest generation (M0).
- `src/storage/` — lightweight CSV/JSON/NPZ persistence with path-traversal-safe composite ID mapping (M0).
- `src/preprocessing/` — pure NumPy/SciPy 8-stage shared pipeline, NPZ caching, and visualization helpers (M1).
- `src/classical/` — Crossing Number extraction, 8-rule validation, JSON templates, 3 matchers, 1:1 & 1:N modes (M2–M4).
- `src/evaluation/` — engine-agnostic verification/identification metrics, leakage-free protocols, plots, and PDF builder (M5, M8).
- `src/deep_learning/` — PyTorch Siamese CNN, shared-preprocessing dataset, pair/triplet samplers, trainer, inference (M6).
- `app/` — multi-page Streamlit UI calling strictly `src/` modules (M7).

---

## 5. Dataset Description and Characteristics

| Database | Source Dir | Images | Readable | Identities | Dimensions (W×H) | Format / Mode | DPI Tag | Duplicate Hashes |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| `DB1_B` | `DB1` | 80 | 80 | 10 (`101–110`) | `640×480` | TIFF / `L` | `(1.0, 1.0)` | 0 |
| `DB2_B` | `DB2` | 80 | 80 | 10 (`101–110`) | `328×364` | TIFF / `L` | `(1.0, 1.0)` | 0 |
| `DB3_B` | `DB3` | 80 | 80 | 10 (`101–110`) | `300×480` | TIFF / `L` | `(1.0, 1.0)` | 0 |

- **CRC integrity:** All 80/80 extracted images per database match `DB{1,2,3}_B.zip` with 0 mismatches; 240 unique SHA-256 hashes globally.
- **Confirmed filename collisions:** All **80/80 raw filenames** appear identically in all three databases, motivating composite IDs (`<database_name>/<filename>`) and database-scoped identities (`<database_name>/<finger_id>`).
- **Sensor polarity differences:** `DB1_B` bright background (`80.12%` pixels ≥ 250), `DB2_B` constant `12.21%` bright border padding, `DB3_B` dark background (`22.00%` pixels ≤ 5, max intensity `240`).

---

## 6. Dataset Preparation and Experimental Protocols

- Raw files are never modified; manifests live in `data/manifests/{DB1_B,DB2_B,DB3_B}_manifest.csv`, `fvc2004_manifest.csv`, and `dataset_validation.json`.
- **Independent databases:** `DB1_B`, `DB2_B`, and `DB3_B` are never mixed into shared identities.
- **Forward split:** Gallery = impressions `1–4`, Probe = `5–8`. **Reversed split:** Gallery = `5–8`, Probe = `1–4`.
- **Leakage-free threshold calibration:** Derived strictly on internal gallery-vs-gallery off-diagonal pairs (`i != j`), never touching test probes.
- **Deep learning protocol:** Strict **identity-disjoint 2-fold CV** (`fold_A`: train `101–105`, test `106–110`; `fold_B`: train `106–110`, test `101–105`) plus cross-DB zero-shot transfer (`DB1_B+DB2_B → DB3_B`).

---

## 7. Shared Fingerprint Preprocessing Pipeline

Pure NumPy/SciPy/Pillow 8-stage pipeline (`src/preprocessing/`): grayscale loading → HWJ normalization (`m0=100, v0=100`) → polarity-invariant block-std ROI segmentation → squared-gradient orientation/coherence → oriented x-signature frequency → single-`rfft2` quantized Gabor enhancement → `gabor_zero` binarization (`1 = ridge`) → vectorized Zhang-Suen thinning.

| Database | ROI Cov (%) | Coherence | Valid Freq | Wavelength (px) | Avg Filters | Ridge (%) | Skeleton px | Thin Iters | Converged | Mean Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DB1_B` | `21.41` | `0.69` | `0.95` | `9.18` | `54.12` | `49.76` | `7,570` | `6.70` | `80/80` | `514.36` |
| `DB2_B` | `53.69` | `0.67` | `0.91` | `9.40` | `51.16` | `49.19` | `7,134` | `6.34` | `80/80` | `257.48` |
| `DB3_B` | `50.74` | `0.71` | `0.95` | `8.43` | `82.04` | `50.46` | `8,951` | `6.85` | `80/80` | `361.84` |

![DB1_B Preprocessing](assets/report/01_preprocessing_DB1_B.png)
![DB3_B Preprocessing](assets/report/01_preprocessing_DB3_B.png)

---

## 8. Classical Minutiae Extraction Using Crossing Number

Vectorized Rutovitz CN computation (`CN(P) = 0.5 × sum |P_i - P_(i+1)|`, `P_9 = P_1`) extracts ridge endings (`CN=1`) and bifurcations (`CN=3`), logging full CN histograms. Branch tracing assigns directed orientations in `[0, 2π)` for endings (along ridge) and bifurcations (stem opposite the narrowest fork), resolving axial `π` ambiguity. Quality combines local orientation coherence and normalized distance to ROI edge.

---

## 9. Minutiae Validation and Template Representation

Dedicated 8-rule validator (`image_border`, `roi_border`, `small_component`, `low_coherence`, `crossing_artifact`, `spur`, `broken_ridge`, `same_type_cluster`) preserves exact per-rule rejection counts without blanket distance pruning. Templates are persisted separately per impression as JSON under `data/templates/cn_hwj_v1/`.

| Database | Candidates | Validated | Endings | Bifurcations | Retention (%) | Quality | Min / Med / Max | Extract (ms) | Validate (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `DB1_B` | `125.05` | `39.35` | `15.26` | `24.09` | `30.61` | `0.78` | `10 / 37.0 / 108` | `34.83` | `33.88` |
| `DB2_B` | `119.35` | `39.36` | `16.56` | `22.80` | `30.91` | `0.77` | `4 / 32.5 / 106` | `14.03` | `13.77` |
| `DB3_B` | `146.10` | `53.94` | `20.31` | `33.62` | `36.94` | `0.77` | `30 / 53.0 / 96` | `17.83` | `17.27` |

![Minutiae Validation](assets/report/02_minutiae_validation_DB3_B.png)

---

## 10. Classical Matching Algorithm

Balanced exploratory comparison (160 genuine + 160 sampled impostor pairs/DB, gallery `1–4` vs probe `5–8`):

| Database | Config | Gen Mean | Imp Mean | ROC-AUC | Mean Matched (G/I) | Time (ms) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `DB1_B` | `centroid_default` | `0.086` | `0.055` | `0.6611` | `3.21 / 2.13` | `0.2` |
| `DB1_B` | `hough_soft_type` | `0.215` | `0.138` | `0.8269` | `8.59 / 5.51` | `11.2` |
| `DB1_B` | `hough_strict_type` | `0.197` | `0.116` | `0.8561` | `7.12 / 4.28` | `10.3` |
| `DB1_B` | `ransac_soft_type` | `0.248` | `0.169` | `0.8598` | `9.89 / 6.77` | `182.4` |
| `DB2_B` | `centroid_default` | `0.068` | `0.053` | `0.5676` | `2.65 / 2.13` | `0.2` |
| `DB2_B` | `hough_soft_type` | `0.214` | `0.134` | `0.7977` | `8.22 / 5.47` | `11.7` |
| `DB2_B` | `hough_strict_type` | `0.194` | `0.112` | `0.8009` | `6.80 / 4.21` | `9.5` |
| `DB2_B` | `ransac_soft_type` | `0.233` | `0.163` | `0.7721` | `9.05 / 6.66` | `161.0` |
| `DB3_B` | `centroid_default` | `0.120` | `0.079` | `0.6590` | `6.45 / 4.24` | `0.3` |
| `DB3_B` | `hough_soft_type` | `0.258` | `0.156` | `0.8954` | `14.11 / 8.51` | `17.8` |
| `DB3_B` | `hough_strict_type` | `0.227` | `0.127` | `0.8887` | `12.16 / 6.81` | `16.3` |
| `DB3_B` | `ransac_soft_type` | `0.285` | `0.181` | `0.9311` | `15.56 / 9.89` | `335.5` |

Selected default: `hough_alignment` with `require_same_type=true` (**15×–20× faster** than `ransac_edge`). All similarity scores are uncalibrated `[0, 1]` values, not probabilities.

![Genuine Match](assets/report/03_matching_genuine_DB3_B.png)
![Impostor Match](assets/report/04_matching_impostor_DB3_B.png)

---

## 11. Verification (1:1) Implementation

`verify_identity` (`src/classical/recognition.py`) enforces single-database namespace matching, compares the probe against all enrolled impressions of the claimed identity, aggregates via `max` (default), `mean`, or `top_2_mean`, and returns `VerificationResult` with decision, threshold, per-template scores, best `MatchResult`, and latency.

---

## 12. Identification (1:N) Implementation

`identify_probe` searches the full single-database gallery, aggregates scores per `identity_id`, ranks candidates deterministically, and returns either the top-1 identity (`closed_set`) or `"Unknown"` when below `threshold` (`open_set`). No manual enrollment or registration exists.

---

## 13. Evaluation Methodology

Engine-agnostic module `src/evaluation/` implements vectorized FAR/FRR sweeping, linear-interpolation EER, ROC-AUC, `TAR@FAR` (`0.01, 0.05, 0.10`), distribution summaries, closed-set `Rank-1`, `Rank-5`, CMC (with small-gallery chance baseline), and rotating 5-fold leave-2-identities-out open-set `FPIR`/`FNIR`.

---

## 14. Verification Results (Full 80×80 Classical Matrices)

| Database | Protocol | Pair EER | Pair AUC | Val Thr | FAR / FRR @ Val | TAR@5% | Agg (`max`) EER | Agg (`max`) AUC |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `DB1_B` | Forward `1–4→5–8` | `23.75%` | `0.8281` | `0.150` | `24.8% / 23.1%` | `35.0%` | `7.78%` | `0.9677` |
| `DB1_B` | Reversed `5–8→1–4` | `23.75%` | `0.8281` | `0.155` | `22.2% / 25.0%` | `35.0%` | `10.28%` | `0.9477` |
| `DB2_B` | Forward `1–4→5–8` | `27.50%` | `0.8093` | `0.149` | `26.4% / 29.4%` | `33.8%` | `14.44%` | `0.9518` |
| `DB2_B` | Reversed `5–8→1–4` | `27.50%` | `0.8093` | `0.142` | `30.9% / 23.8%` | `33.8%` | `15.56%` | `0.9378` |
| `DB3_B` | Forward `1–4→5–8` | `20.00%` | `0.8806` | `0.168` | `18.3% / 23.1%` | `51.3%` | `7.50%` | `0.9871` |
| `DB3_B` | Reversed `5–8→1–4` | `20.00%` | `0.8806` | `0.155` | `25.3% / 13.8%` | `51.3%` | `3.89%` | `0.9952` |

![ROC](assets/report/05_roc_classical_fwd.png)
![DET](assets/report/06_det_classical_fwd.png)
![EER](assets/report/07_eer_DB3_B.png)
![Score Distributions](assets/report/08_score_dist_DB3_B.png)

---

## 15. Identification Results (Full 80×80 Classical Matrices)

| Database | Protocol | Rank-1 (%) | Rank-5* (%) | Open FPIR @ Val (%) | Open FNIR @ Val (%) | Mean Search (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `DB1_B` | Forward `1–4→5–8` | `90.0` | `100.0` | `62.5` | `9.4` | `326.0` |
| `DB1_B` | Reversed `5–8→1–4` | `85.0` | `95.0` | `30.0` | `20.0` | `326.0` |
| `DB2_B` | Forward `1–4→5–8` | `80.0` | `100.0` | `47.5` | `26.9` | `305.2` |
| `DB2_B` | Reversed `5–8→1–4` | `80.0` | `95.0` | `70.0` | `17.5` | `305.2` |
| `DB3_B` | Forward `1–4→5–8` | `92.5` | `100.0` | `5.0` | `27.5` | `574.8` |
| `DB3_B` | Reversed `5–8→1–4` | `97.5` | `100.0` | `57.5` | `1.9` | `574.8` |

*\*With `N = 10` gallery identities, random guessing already yields `Rank-5 = 50.0%`.*

![CMC](assets/report/09_cmc_classical_fwd.png)
![Open-Set](assets/report/10_openset_classical_fwd.png)

---

## 16. Deep Learning Architecture and Methodology

Compact shared-weight PyTorch `SiameseNetwork` (`4` Conv2d+BatchNorm+ReLU blocks, `AdaptiveAvgPool2d(1)`, Dropout `0.2`, 64-D L2-normalized embedding). Consumes exclusively shared M1 outputs (`enhanced`, `normalized`, or `skeleton`, ROI-cropped & resized to `128×128`). Supports Contrastive loss (margin `0.5`) and Triplet loss (margin `0.3`), cosine and Euclidean similarity, and strict identity-leakage assertions. Trained on NVIDIA Quadro P2000 GPU (`torch 2.6.0+cu124`).

---

## 17. Deep Learning Experimental Results

### `DB3_B` Ablation (Strict Identity-Disjoint 2-Fold CV)

| Config | Input | Loss | Similarity | Pair AUC | Pair EER | Agg AUC | Rank-1 (`N=5`) | Infer (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `skeleton_contrastive_cosine` | `skeleton` | contrastive | cosine | **`0.9476`** | **`11.88%`** | **`0.9697`** | **`82.5%`** | `0.483` |
| `enhanced_triplet_cosine` | `enhanced` | triplet | cosine | `0.8799` | `17.50%` | `0.9069` | `77.5%` | `0.485` |
| `enhanced_contrastive_euclidean` | `enhanced` | contrastive | euclidean | `0.8669` | `23.12%` | `0.9170` | `75.0%` | `0.486` |
| `enhanced_contrastive_cosine` | `enhanced` | contrastive | cosine | `0.8601` | `21.88%` | `0.9134` | `77.5%` | `0.515` |
| `normalized_contrastive_cosine` | `normalized` | contrastive | cosine | `0.7591` | `30.00%` | `0.7775` | `60.0%` | `0.482` |

![Siamese Ablation](assets/report/11_siamese_ablation_DB3_B.png)

### Cross-DB Zero-Shot Transfer (`DB1_B + DB2_B` → `DB3_B`, `enhanced`)
- Pairwise: `EER = 34.17%`, `AUC = 0.7167`, `TAR@FAR=5% = 20.6%` (`FAR=27.7%, FRR=40.6%` at calibrated threshold `0.9949`).
- Aggregated (`max`): `EER = 27.50%`, `AUC = 0.7928`; closed-set `Rank-1 = 42.5%`, `Rank-5 = 87.5%`.
- Open-set (calibrated threshold `0.9983`): `FPIR = 67.5%`, `FNIR = 60.6%`.

---

## 18. Classical vs Deep Learning Comparison

Mean over both identical unseen 5-identity folds (`fold_A`: `106–110`, `fold_B`: `101–105`):

| Database | Engine | Pair EER | Pair AUC | Agg EER | Agg AUC | Rank-1 (`N=5`) | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DB1_B` | Classical (`hough_strict`) | **`23.13%`** | `0.825` | **`6.88%`** | **`0.972`** | **`92.5%`** | `8.15 ms/pair` |
| `DB1_B` | Siamese (`enhanced`) | `27.97%` | `0.770` | `25.63%` | `0.817` | `45.0%` | **`0.49 ms/img`** |
| `DB1_B` | Siamese (`skeleton`) | `24.85%` | **`0.832`** | `20.63%` | `0.867` | `60.0%` | `0.51 ms/img` |
| `DB2_B` | Classical (`hough_strict`) | **`28.60%`** | **`0.806`** | **`14.38%`** | **`0.947`** | **`87.5%`** | `7.63 ms/pair` |
| `DB2_B` | Siamese (`enhanced`) | `41.88%` | `0.647` | `35.00%` | `0.708` | `40.0%` | **`0.48 ms/img`** |
| `DB2_B` | Siamese (`skeleton`) | `36.88%` | `0.681` | `32.50%` | `0.737` | `37.5%` | `0.49 ms/img` |
| `DB3_B` | Classical (`hough_strict`) | `18.75%` | `0.879` | `8.75%` | **`0.984`** | **`97.5%`** | `14.37 ms/pair` |
| `DB3_B` | Siamese (`enhanced`) | `26.88%` | `0.825` | `23.75%` | `0.858` | `65.0%` | **`0.48 ms/img`** |
| `DB3_B` | Siamese (`skeleton`) | **`11.41%`** | **`0.948`** | **`8.13%`** | `0.970` | `85.0%` | `0.50 ms/img` |

![Classical vs Siamese](assets/report/12_classical_vs_siamese_3db.png)

---

## 19. Processing-Time and Computational Analysis

![Latency](assets/report/13_latency_comparison.png)

- Shared 8-stage preprocessing (CPU): `514 ms` (`DB1_B`), `257 ms` (`DB2_B`), `362 ms` (`DB3_B`).
- CN extraction + 8-rule validation (CPU): `68.7 ms` (`DB1_B`), `27.8 ms` (`DB2_B`), `35.1 ms` (`DB3_B`).
- Classical match latency: `7.63–14.37 ms/pair` (`305–575 ms` per 40-template 1:N search).
- Siamese GPU encoding: `0.48–0.51 ms/image` (**16×–29× faster** per comparison step).

---

## 20. Streamlit Application and User Workflow

Launch via `streamlit run app/Home.py`:
- **`Home.py`:** live dataset integrity & classical baseline snapshot.
- **`pages/recognition.py`:** uploaded or predefined probe selection, Pipeline Overview & Detailed Inspection, minutiae overlays & rejection breakdown, 1:1 Verification & 1:N Identification (`Unknown` rejection), correspondence plots, timing breakdown.
- **`pages/evaluation.py`:** live ROC/DET/EER/score distributions/CMC/open-set/timing plots, engine comparison, `DB3_B` ablation, and CSV export.
- Zero manual enrollment or registration. Verified by 3 passing headless `AppTest` smoke tests.

---

## 21. Engineering Decisions and Implementation Challenges

1. **Pure NumPy/SciPy preprocessing:** Avoided OpenCV/scikit-image ABI risk with NumPy 2.5 + PyTorch.
2. **Single-`rfft2` Gabor bank:** `4.5×–7×` speedup with `corr = 1.000000` equivalence.
3. **ROI threshold scale fix (`672ac9d`):** Lowering `min_std_threshold` from `6.0` to `1.0` restored adaptivity after HWJ normalization (`std = 10.0`).
4. **Composite-ID namespace isolation:** Prevented 80/80 filename collisions across sensors.
5. **Follow-up 3-DB skeleton validation:** Confirmed the `DB3_B` ablation finding held across all 3 sensors.

---

## 22. Limitations and Threats to Validity

- Only `10` identities × `8` impressions per database (`5` train IDs per DL fold; random Rank-5 = `50%`).
- Uncalibrated `(1.0, 1.0)` TIFF DPI tags.
- Rigid alignment does not model elastic skin deformation or rotations beyond `±45°`.
- Faint/partial `DB2_B` prints yield as few as `4` validated minutiae.
- Cross-sensor Siamese embeddings collapse into a narrow cone near cosine `1.0`.
- 1:1 EER thresholds produce high 1:N open-set FPIR without separate open-set calibration.

---

## 23. Conclusions and Future Improvements

Classical minutiae matching (CN + 8-rule validation + Hough alignment + Kabsch SVD) is the strongest, most explainable, and training-free engine on FVC2004 B. Shared `skeleton` inputs proved dramatically stronger than `enhanced` or `normalized` for compact Siamese CNNs under extreme data scarcity, achieving major latency advantages. Future work: larger multi-sensor datasets, GPU tensor augmentation, non-rigid alignment, local minutia cylinder descriptors (MCC), and dedicated open-set threshold calibration.

---

## 24. References

- Maio, D. et al. (2004). *FVC2004: Third Fingerprint Verification Competition.*
- Hong, L., Wan, Y., & Jain, A. (1998). *Fingerprint image enhancement: algorithm and performance evaluation.* IEEE TPAMI, 20(8), 777–789.
- Zhang, T. Y., & Suen, C. Y. (1984). *A fast parallel algorithm for thinning digital patterns.* Comm. ACM, 27(3), 236–239.
- Rutovitz, D. (1966). *Pattern recognition.* JRSS Series A.
- Kabsch, W. (1976). *A solution for the best rotation to relate two sets of vectors.* Acta Crystallographica A32.
- Hadsell, R., Chopra, S., & LeCun, Y. (2006). *Dimensionality reduction by learning an invariant mapping.* CVPR.
- Maltoni, D., Maio, D., Jain, A. K., & Prabhakar, S. (2009). *Handbook of Fingerprint Recognition.* Springer.

---

## 25. Appendices

- **Notebooks (10/10 executed, 0 errors):** `01_dataset_exploration` through `10_classical_vs_deep_learning`.
- **Saved configs:** `experiments/configs/{preprocessing_default,minutiae_default,matcher_default,siamese_default,siamese_skeleton_best}.json`.
- **Saved results:** `data/manifests/*`, `experiments/results/*.{csv,json,npz}`.
- **Reproducibility:**
  ```bash
  conda activate ml_dl
  python -m src.data.manifest
  pytest
  python -m src.evaluation.build_report
  streamlit run app/Home.py
  ```
- **Final test status:** `93 / 93` passed (`14.40s`).
