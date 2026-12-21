# Minutiae Extraction, Validation & Templates (`src/classical/`)

> **Status:** Milestone **M2** completed. Uses thinned skeletons, ROI masks, orientation fields, and coherence maps produced exclusively by the shared preprocessing pipeline (M1).

## 1. Crossing Number (CN) Extraction

Implemented in `src/classical/minutiae_extraction.py` using Rutovitz's Crossing Number formula over the clockwise 8-neighborhood $(P_1 \dots P_8, P_9 = P_1)$:

$$\text{CN}(P) = \frac{1}{2} \sum_{i=1}^{8} |P_i - P_{i+1}|$$

- `CN = 1`: Ridge ending candidate (`"ending"`).
- `CN = 3`: Ridge bifurcation candidate (`"bifurcation"`).
- `CN = 2`: Normal ridge continuation (counted in histogram, not a candidate).
- Other values (`0` isolated, `4` crossing, etc.): recorded in `cn_counts` diagnostics only.

### Directed Minutia Orientation (`[0, 2π)`)
- **Ending:** Traces up to `trace_steps = 8` pixels along its connected ridge branch and computes `atan2(Δy, Δx) % 2π`.
- **Bifurcation:** Identifies up to 3 distinct foreground branch entry runs around the circular ring, traces each branch, picks the pair with the smallest angular separation as the forked branches, and assigns the third (stem) branch angle as the minutia orientation.
- Falls back to the shared axial orientation field when tracing cannot resolve direction.

### Quality Estimate (`[0, 1]`)
`quality = clip(0.5 * local_coherence + 0.5 * min(1.0, roi_distance / 20.0), 0, 1)`

## 2. Multi-Rule Validation Stage

Implemented separately in `src/classical/minutiae_validation.py` so raw candidates and validated minutiae can be inspected independently. Every rejected minutia retains its exact rejection reason:

| Rule | Condition (Default) | Target Artifact |
| --- | --- | --- |
| `image_border` | Within `10 px` of image edge | Border truncation |
| `roi_border` | Distance to `~roi_mask` `< 10.0 px` | Ridges cut off by ROI boundary |
| `small_component` | 8-connected skeleton component `< 15 px` | Isolated dots / short noise fragments |
| `low_coherence` | Local orientation coherence `< 0.15` | Blurry / noisy ridge regions |
| `crossing_artifact` | Within `3.0 px` of any `CN >= 4` pixel | Skeleton crossings |
| `spur` | Ending connected along skeleton path (`<= 12 px` Euclidean) to bifurcation | Preprocessing hair/spur branches (removes pair) |
| `broken_ridge` | Two endings within `14 px`, opposing orientations (`<= 40°`), collinear with gap (`<= 40°`) | Broken ridge gaps (removes pair) |
| `same_type_cluster` | Same-type minutiae within `4.0 px` | Adjacent duplicate skeleton pixels (keeps higher-quality one) |

No aggressive blanket radius pruning is applied, so genuine nearby minutiae remain intact.

## 3. Minutia & Template Representation

- `Minutia` (`src/classical/models.py`): `x`, `y`, `minutiae_type`, `orientation` (`[0, 2π)`), `quality` (`[0, 1]`).
- `FingerprintTemplate`: preserves `template_id` (`<DB>/<filename>`), `identity_id` (`<DB>/<finger_id>`), `database_name`, `source_record_id`, image dimensions, immutable tuple of validated minutiae, and `quality_summary`.
- Each impression is saved separately as JSON under `data/templates/cn_hwj_v1/<DB>/<stem>.json` (gitignored); impressions are never merged.

## 4. Measured Results Across All 240 FVC2004 B Templates

Config: `experiments/configs/minutiae_default.json` (`cn_hwj_v1`).  
Metrics: `experiments/results/m2_minutiae_metrics.csv`, `experiments/results/m2_minutiae_summary.json`.

| Database | Candidates (mean) | Validated (mean) | Endings | Bifurcations | Retention (%) | Mean Quality | Validated (min/med/max) | Extract (ms) | Validate (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `DB1_B` | `125.05` | `39.35` | `15.26` | `24.09` | `30.61` | `0.78` | `10 / 37.0 / 108` | `34.83` | `33.88` |
| `DB2_B` | `119.35` | `39.36` | `16.56` | `22.80` | `30.91` | `0.77` | `4 / 32.5 / 106` | `14.03` | `13.77` |
| `DB3_B` | `146.10` | `53.94` | `20.31` | `33.62` | `36.94` | `0.77` | `30 / 53.0 / 96` | `17.83` | `17.27` |

Total rejections across 80 images per database:

| Database | `roi_border` | `low_coherence` | `spur` | `small_component` | `same_type_cluster` | `broken_ridge` | `crossing_artifact` | `image_border` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DB1_B` | 5,826 | 234 | 422 | 50 | 230 | 86 | 8 | 0 |
| `DB2_B` | 5,294 | 230 | 468 | 151 | 165 | 84 | 4 | 3 |
| `DB3_B` | 5,608 | 636 | 630 | 82 | 314 | 94 | 9 | 0 |

## 5. Known Limitations

- One or more very low-contrast/partial `DB2_B` impressions drop to as few as **4 validated minutiae**, which will limit geometric matching accuracy on those probes in M3.
- Bifurcation/ending counts lean toward bifurcations (`~60%`) because residual bridges or slight ridge merging occasionally convert endings into bifurcations.
- Validation thresholds are currently shared globally across all three sensors.

## 6. References

- Rutovitz, D. (1966). *Pattern recognition.* Journal of the Royal Statistical Society: Series A.
- Maltoni, D., Maio, D., Jain, A. K., & Prabhakar, S. (2009). *Handbook of Fingerprint Recognition.* Springer.
