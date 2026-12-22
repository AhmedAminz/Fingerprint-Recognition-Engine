# Limitations and Threats to Validity

> Updated continuously as new findings emerge. Currently covers dataset and environment constraints identified during **M0**.

## Dataset Limitations (FVC2004 B Subsets)

1. **Very small sample size:** Only **10 identities × 8 impressions = 80 images** per database (240 images total across `DB1_B`, `DB2_B`, and `DB3_B`). This severely limits statistical power for verification metrics (EER, FAR at low operating points), identification metrics (especially Rank-5 with a 10-identity gallery), and deep-learning generalization.
2. **Independent sensors without cross-sensor pairing:** `DB1_B`, `DB2_B`, and `DB3_B` come from different acquisition setups and image sizes (`640×480`, `328×364`, `300×480`) and must not be pooled into shared identities.
3. **Uncalibrated TIFF DPI metadata:** Every TIFF header reports `(1.0, 1.0)` DPI. Image-space measurements cannot be automatically converted to millimeters from file headers alone.
4. **Cross-database background/contrast differences:** `DB1_B` has a bright background with some low-contrast images (`min std = 20.26`), `DB2_B` has a fixed `12.21%` bright border region, and `DB3_B` has a dark background capped at intensity `240`. Naive global thresholding will fail across databases.
5. **No `A` subsets or `DB4`:** By project specification, evaluation and deep-learning experiments are restricted to `DB1_B`, `DB2_B`, and `DB3_B`. Deep-learning results will therefore be exploratory comparisons rather than production-grade benchmarks.

## Environment Notes

- `nbconvert` is not installed; notebooks are executed via `ipykernel` / `jupyter_client` or interactively in VS Code / Jupyter.
- Shared preprocessing uses pure NumPy/SciPy/Pillow (no `opencv-python` or `scikit-image` dependency).

## Preprocessing Limitations (M1)

- Default parameters (`default_hwj_v1`) are shared globally across all three sensors; very faint/dry `DB1_B` impressions still yield small ROIs (~7% coverage).
- Block-smoothed orientation/frequency estimation can soften ridge flow near singular points (cores and deltas).

## Minutiae Extraction & Validation Limitations (M2)

- At least one low-contrast/partial `DB2_B` template yields only **4 validated minutiae**, leaving very few geometric correspondences for classical matching.
- Bifurcations outnumber endings (~60% vs ~40%), likely due to occasional ridge bridging during enhancement/thinning.

## Classical Matching Limitations (M3)

- Rigid transforms `(Δθ, tx, ty)` cannot compensate for non-linear elastic skin distortion present in FVC2004 impressions.
- `max_rotation_deg = 45°` rejects extreme finger rotations beyond `±45°`.
- Similarity scores are uncalibrated geometric values in `[0, 1]`, not probabilities.

## Evaluation Limitations (M5)

- With `10` identities per database, random guessing already achieves **Rank-5 = 50%**.
- Validation thresholds tuned for 1:1 EER are not optimal for 1:N open-set Unknown rejection (taking `max` over multiple enrolled impostor identities increases FPIR).
- `TAR@FAR=1%` and low-FAR operating points have coarse quantization because each database split contains limited impostor pairs.

## Deep Learning Limitations (M6)

- Only `5` training identities exist per within-DB fold (`20` in cross-DB `DB1_B+DB2_B → DB3_B`), far below typical biometric metric-learning datasets.
- Cross-sensor domain shift causes sharp degradation (`DB3_B` zero-shot `pair AUC = 0.7167`, `Rank-1 = 42.5%`).
- Training uses CPU-side `scipy.ndimage.rotate` augmentation; GPU-side tensor transforms would reduce training time substantially.
