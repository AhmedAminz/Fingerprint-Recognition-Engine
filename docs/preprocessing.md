# Shared Preprocessing Pipeline (`src/preprocessing/`)

> **Status:** Milestone **M1** completed. Both the classical minutiae engine (M2–M4) and the deep learning engine (M6) consume outputs exclusively from this shared pipeline.

## 1. Architecture & Stage Summary

`PreprocessingPipeline` (`src/preprocessing/pipeline.py`) executes 8 sequential, modular, configurable stages and returns a structured `PreprocessingResult` containing every intermediate image, orientation coherence map, per-stage parameters, wall-clock timing, and diagnostics.

| # | Stage Key | Algorithm | Output Dtype / Range | Key Diagnostics |
| --- | --- | --- | --- | --- |
| 1 | `grayscale` | Pillow `L`-mode conversion | `uint8`, `[0, 255]` | shape, mean, std, min, max |
| 2 | `normalized` | Hong-Wan-Jain mean/variance normalization | `float32` (`m0=100, v0=100`) | mean, std, min, max |
| 3 | `roi_mask` | Block std threshold + closing + hole fill + largest component + erosion | `uint8`, `{0, 1}` | `roi_coverage_pct`, `roi_pixels` |
| 4 | `orientation` | Squared-gradient double-angle averaging (Rao / HWJ) | `float32`, `[0, pi)` + `coherence [0, 1]` | `mean_coherence_in_roi` |
| 5 | `frequency` | Oriented x-signature peak spacing (HWJ) | `float32`, cycles/pixel (`0` outside ROI) | `valid_block_ratio`, `median_wavelength_px` |
| 6 | `enhanced` | Quantized oriented Gabor filter bank (single precomputed 2-D `rfft2`) | `float32`, zero-centered & unit-std in ROI | `num_filters_applied`, `unique_frequencies` |
| 7 | `binary` | Zero-threshold Gabor (`gabor_zero`) or `adaptive_mean` + small-speckle removal | `uint8`, `{0, 1}` (`1 = ridge`) | `ridge_pixels`, `ridge_ratio_in_roi_pct` |
| 8 | `skeleton` | Vectorized Zhang-Suen (1984) parallel thinning | `uint8`, `{0, 1}` (1-px wide) | `iterations`, `converged`, `skeleton_pixels` |

## 2. Coordinate & Polarity Conventions

- **Orientation angle `theta` in `[0, pi)`** points **along the ridge tangent** in image coordinates (`x` right, `y` down): horizontal ridge = `0`, vertical ridge = `pi/2`, down-right diagonal (`y = x`) = `pi/4`. Verified to `< 0.5°` error (`0.00°` on clean synthetic sine ridges).
- **Gabor wavevector** aligns orthogonally to `theta`: `x' = -x sin(theta) + y cos(theta)`.
- **Ridge polarity:** dark ridges map to negative Gabor responses and `1` in both `binary` and `skeleton`; bright valleys and background map to `0`.

## 3. Key Engineering Decisions & Justifications

1. **Pure NumPy/SciPy implementation (no OpenCV/scikit-image added):** Avoids unnecessary C++ dependency weight and NumPy 2.5 ABI risk with `torch 2.6.0+cu124`, while keeping every mathematical operation transparent and inspectable.
2. **Precomputed 2-D `rfft2` Gabor bank:** Computing `np.fft.rfft2` of the centered image once per image gave a **4.5×–7× speedup** over repeated `scipy.ndimage.convolve` calls while preserving `corr = 1.000000` equivalence on masked inputs.
3. **ROI threshold scale calibration fix (`672ac9d`):**
   - Initial `min_std_threshold = 6.0` dominated `std_threshold_ratio * p90_std` because normalization sets global `std = 10.0` (`p90` averages `8.5–13.4`). On `DB2_B`, this collapsed ROI coverage as low as `1.5%`.
   - Calibrating `min_std_threshold = 1.0` and `std_threshold_ratio = 0.30` restored proper adaptivity across all three sensors (`DB2_B` mean rose from `25.5%` to `53.69%`).
4. **Zero-centered masked input to Gabor:** Subtracting ROI mean and zeroing non-ROI pixels before FFT filtering prevents bright/dark borders (especially `DB2_B` padding and `DB3_B` dark background) from leaking artifacts inside the ROI boundary.
5. **Composite-ID NPZ caching:** `save_preprocessing_result` persists arrays (`.npz`) and metadata (`.json`) under `data/processed/<config_name>/<database_name>/<stem>.*`, preserving strict namespace isolation.

## 4. Measured Results Across All 240 FVC2004 B Images

Configuration: `experiments/configs/preprocessing_default.json` (`default_hwj_v1`).  
Raw metrics: `experiments/results/m1_preprocessing_metrics.csv` and `experiments/results/m1_preprocessing_summary.json`.

| Database | Images | ROI Coverage (%) | Mean Coherence | Valid Freq Ratio | Median Wavelength (px) | Avg Gabor Filters | Ridge Ratio in ROI (%) | Skeleton Pixels | Thin Iters | Converged | Mean Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DB1_B` | 80 | `21.41` | `0.69` | `0.95` | `9.18` | `54.12` | `49.76` | `7,570` | `6.70` | `80/80` | `514.36` |
| `DB2_B` | 80 | `53.69` | `0.67` | `0.91` | `9.40` | `51.16` | `49.19` | `7,134` | `6.34` | `80/80` | `257.48` |
| `DB3_B` | 80 | `50.74` | `0.71` | `0.95` | `8.43` | `82.04` | `50.46` | `8,951` | `6.85` | `80/80` | `361.84` |

## 5. Modules & How to Run

- `src/preprocessing/config.py` — immutable configuration dataclasses (`to_dict` / `from_dict`).
- `src/preprocessing/models.py` — `StageOutput`, `PreprocessingResult`, `STAGE_ORDER`.
- `src/preprocessing/normalization.py` — Stages 1–3 (`load_grayscale`, `normalize_image`, `segment_roi`).
- `src/preprocessing/ridge_features.py` — Stages 4–5 (`estimate_orientation`, `estimate_frequency`).
- `src/preprocessing/enhancement.py` — Stages 6–8 (`build_gabor_kernel`, `enhance_gabor`, `binarize_image`, `thin_zhang_suen`, `enhanced_to_uint8`).
- `src/preprocessing/pipeline.py` — `PreprocessingPipeline`, NPZ/JSON cache and config helpers.
- `src/preprocessing/visualization.py` — `render_stage_on_axis`, `plot_pipeline_overview`, `plot_stage_detail`.

```bash
conda activate ml_dl
pytest tests/test_preprocessing.py
```

## 6. Known Limitations

- The default `config` uses a single global parameter set across all three databases; very faint/dry `DB1_B` impressions still produce smaller ROIs (down to ~7% area).
- Block-based orientation and frequency estimation smooth across singular points (cores/deltas), which can soften enhancement directly at high-curvature centers.
- `DB3_B` requires ~82 quantized Gabor filter evaluations on average due to slightly wider frequency variation; `frequency_quantization = 0.02` can be explored later if lower latency is needed.

## 7. References

- Hong, L., Wan, Y., & Jain, A. (1998). *Fingerprint image enhancement: algorithm and performance evaluation.* IEEE TPAMI, 20(8), 777–789.
- Rao, A. R. (1990). *A Taxonomy for Texture Description and Identification.* Springer-Verlag.
- Zhang, T. Y., & Suen, C. Y. (1984). *A fast parallel algorithm for thinning digital patterns.* Communications of the ACM, 27(3), 236–239.
