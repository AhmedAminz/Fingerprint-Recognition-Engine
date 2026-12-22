# Classical Minutiae Matching (`src/classical/matching.py`)

> **Status:** Milestone **M3** completed. Similarity scores returned by all matchers are **uncalibrated geometric values in `[0, 1]`** and must NOT be interpreted as probabilities.

## 1. Implemented Algorithms

All three matchers share a unified interface (`match_templates(probe, gallery, config, method=...)`), return structured `MatchResult` objects (score, matched count, probe/gallery counts, `RigidTransform`, matched pairs, runtime, metadata), enforce strict **one-to-one** assignment within `(dist_tol=15.0 px, angle_tol_deg=20.0°)`, and support configurable minutia-type compatibility (`require_same_type`) and score normalization (`geom_mean`, `dice`, `min_norm`).

| Method | Alignment Strategy | Rotation Aware | Refinement |
| --- | --- | --- | --- |
| `baseline_centroid` | Aligns minutiae centroids `(tx, ty)` | No (`0°`) | None |
| `hough_alignment` | Hough-bin voting over compatible `(probe_i, gallery_j)` pairs in `(Δθ, tx, ty)` (`|Δθ| ≤ 45°`, top `16` bins) | Yes | Iterative 2-D Kabsch SVD (`det(R)=+1`) |
| `ransac_edge` | Edge-seeded RANSAC pairing compatible 2-point ridges by length & relative endpoint angles (up to `250` hypotheses) | Yes | Iterative 2-D Kabsch SVD (`det(R)=+1`) |

### Default Similarity Score (`geom_mean`)
$$\text{score} = \text{clip}\left(\frac{N_{\text{matched, eff}}}{\sqrt{N_{\text{probe}} \cdot N_{\text{gallery}}}},\ 0,\ 1\right)$$

When `require_same_type=False`, cross-type matches are weighted by `type_mismatch_weight=0.7`.

## 2. Exploratory Comparison on FVC2004 B

Protocol: Gallery = impressions `1–4`, Probe = impressions `5–8`; balanced **160 genuine + 160 sampled impostor pairs per database** (`seed=42`).  
Saved results: `experiments/results/m3_matcher_comparison.{csv,json}`, `experiments/results/m3_balanced_pair_scores.csv`.

| Database | Config | Genuine Mean | Impostor Mean | Mean Gap | ROC-AUC | Mean Matched (Gen / Imp) | Mean Time (ms) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `DB1_B` | `centroid_default` | `0.086` | `0.055` | `0.031` | `0.6611` | `3.21 / 2.13` | `0.2` |
| `DB1_B` | `hough_soft_type` | `0.215` | `0.138` | `0.077` | `0.8269` | `8.59 / 5.51` | `11.2` |
| `DB1_B` | `hough_strict_type` | `0.197` | `0.116` | `0.081` | `0.8561` | `7.12 / 4.28` | `10.3` |
| `DB1_B` | `ransac_soft_type` | `0.248` | `0.169` | `0.079` | `0.8598` | `9.89 / 6.77` | `182.4` |
| `DB2_B` | `centroid_default` | `0.068` | `0.053` | `0.015` | `0.5676` | `2.65 / 2.13` | `0.2` |
| `DB2_B` | `hough_soft_type` | `0.214` | `0.134` | `0.080` | `0.7977` | `8.22 / 5.47` | `11.7` |
| `DB2_B` | `hough_strict_type` | `0.194` | `0.112` | `0.082` | `0.8009` | `6.80 / 4.21` | `9.5` |
| `DB2_B` | `ransac_soft_type` | `0.233` | `0.163` | `0.070` | `0.7721` | `9.05 / 6.66` | `161.0` |
| `DB3_B` | `centroid_default` | `0.120` | `0.079` | `0.041` | `0.6590` | `6.45 / 4.24` | `0.3` |
| `DB3_B` | `hough_soft_type` | `0.258` | `0.156` | `0.102` | `0.8954` | `14.11 / 8.51` | `17.8` |
| `DB3_B` | `hough_strict_type` | `0.227` | `0.127` | `0.099` | `0.8887` | `12.16 / 6.81` | `16.3` |
| `DB3_B` | `ransac_soft_type` | `0.285` | `0.181` | `0.104` | `0.9311` | `15.56 / 9.89` | `335.5` |

## 3. Selected Default Configuration

Saved to `experiments/configs/matcher_default.json`:
- **Method:** `hough_alignment`
- **`require_same_type`:** `true` (improved average ROC-AUC over soft typing: `0.8486` vs `0.8400`, reduced mean latency to `9.5–16.3 ms/pair` — **15×–20× faster** than `ransac_edge`).
- `ransac_edge` remains supported as an optional high-recall comparison baseline (strongest on `DB3_B`: `0.9311`).

## 4. Known Limitations

- Rigid alignment (`Δθ, tx, ty`) does not model non-linear elastic skin distortion present in difficult FVC2004 impressions.
- `max_rotation_deg = 45°` rejects extreme finger rotations beyond `±45°`.
- Balanced-pair scores here are exploratory comparisons only; formal threshold-calibrated verification and open/closed-set identification metrics are computed in M4–M5.
- Templates with very few minutiae (e.g., `DB2_B` min = `4`) remain challenging for any geometric point-pattern matcher.

## 5. References

- Maltoni, D., Maio, D., Jain, A. K., & Prabhakar, S. (2009). *Handbook of Fingerprint Recognition.* Springer.
- Kabsch, W. (1976). *A solution for the best rotation to relate two sets of vectors.* Acta Crystallographica A32.
- Fischler, M. A., & Bolles, R. C. (1981). *Random sample consensus: a paradigm for model fitting.* Communications of the ACM.
