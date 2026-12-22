# Deep Learning Engine — PyTorch Siamese CNN (`src/deep_learning/`)

> **Status:** Milestone **M6** completed. Consumes **exclusively** outputs from the shared preprocessing pipeline (M1) and is evaluated through the shared M5 framework with strict identity-level separation.

## 1. Architecture & Methodology

- **Metric-learning (not identity classification):** Twin-branch weight-sharing `SiameseNetwork` wrapping a compact `FingerprintEmbeddingCNN` (`4` Conv2d+BatchNorm+ReLU blocks with `MaxPool`, `AdaptiveAvgPool2d(1)`, Dropout `0.2`, linear projection to `embedding_dim=64`, optional L2 normalization).
- **Shared preprocessing inputs:** `format_shared_output_for_cnn` crops strictly to the shared `roi_mask` bounding box and resizes to `128×128` for any of `"enhanced"`, `"normalized"`, or `"skeleton"` without performing separate enhancement or filtering.
- **Losses implemented:**
  - `ContrastiveLoss` (Hadsell et al., 2006; margin `0.5`).
  - `TripletLoss` (`TripletMarginLoss`; margin `0.3`).
- **Similarity metrics:**
  - `"cosine"`: mapped to `[0, 1]` via `0.5 * (cos + 1)`.
  - `"euclidean"`: bounded similarity `1 / (1 + L2_distance)`.
- **Leakage guards:** `split_by_identity` and `train_siamese_model` assert zero identity overlap between training and validation/test sets.
- **Training hardware:** NVIDIA Quadro P2000 GPU (`torch 2.6.0+cu124`). Model weights are not committed to Git.

## 2. Ablation on `DB3_B` (Strict Identity-Disjoint 2-Fold CV)

Each fold trains on `5` identities and evaluates on the `5` completely unseen identities (`{101–105} ↔ {106–110}`).  
Saved results: `experiments/results/m6_db3_ablation.csv`.

| Configuration | Input | Loss | Similarity | Pair AUC | Pair EER | Agg AUC | Rank-1 (`N=5`) | Infer (ms/img) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `skeleton_contrastive_cosine` | `skeleton` | `contrastive` | `cosine` | **`0.9476`** | **`11.88%`** | **`0.9697`** | **`82.5%`** | `0.49` |
| `enhanced_triplet_cosine` | `enhanced` | `triplet` | `cosine` | `0.8799` | `17.50%` | `0.9069` | `77.5%` | `0.49` |
| `enhanced_contrastive_euclidean` | `enhanced` | `contrastive` | `euclidean` | `0.8669` | `23.12%` | `0.9170` | `75.0%` | `0.49` |
| `enhanced_contrastive_cosine` | `enhanced` | `contrastive` | `cosine` | `0.8601` | `21.88%` | `0.9134` | `77.5%` | `0.49` |
| `normalized_contrastive_cosine` | `normalized` | `contrastive` | `cosine` | `0.7591` | `30.00%` | `0.7775` | `60.0%` | `0.49` |

## 3. Matched 3-DB Benchmark vs Classical Engine (Mean Over 2 Unseen 5-ID Folds)

Saved results: `experiments/results/m6_matched_fold_comparison.csv`, `experiments/results/m6_skeleton_vs_classical.csv`.

| Database | Engine | Pair EER | Pair AUC | Agg (`max`) EER | Agg (`max`) AUC | Rank-1 (`N=5`) | Latency (excl. prep) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DB1_B` | Classical (`hough_strict`) | **`23.13%`** | `0.825` | **`6.88%`** | **`0.972`** | **`92.5%`** | `8.15 ms/pair` |
| `DB1_B` | Siamese (`enhanced`, 25 ep) | `27.97%` | `0.770` | `25.63%` | `0.817` | `45.0%` | **`0.49 ms/img`** |
| `DB1_B` | Siamese (`skeleton`, 20 ep) | `24.85%` | **`0.832`** | `20.63%` | `0.867` | `60.0%` | `0.51 ms/img` |
| `DB2_B` | Classical (`hough_strict`) | **`28.60%`** | **`0.806`** | **`14.38%`** | **`0.947`** | **`87.5%`** | `7.63 ms/pair` |
| `DB2_B` | Siamese (`enhanced`, 25 ep) | `41.88%` | `0.647` | `35.00%` | `0.708` | `40.0%` | **`0.48 ms/img`** |
| `DB2_B` | Siamese (`skeleton`, 20 ep) | `36.88%` | `0.681` | `32.50%` | `0.737` | `37.5%` | `0.49 ms/img` |
| `DB3_B` | Classical (`hough_strict`) | `18.75%` | `0.879` | `8.75%` | **`0.984`** | **`97.5%`** | `14.37 ms/pair` |
| `DB3_B` | Siamese (`enhanced`, 25 ep) | `26.88%` | `0.825` | `23.75%` | `0.858` | `65.0%` | **`0.48 ms/img`** |
| `DB3_B` | Siamese (`skeleton`, 20 ep) | **`11.41%`** | **`0.948`** | **`8.13%`** | `0.970` | `85.0%` | `0.50 ms/img` |

## 4. Cross-Database Zero-Shot Transfer (`DB1_B + DB2_B` → `DB3_B`)

- Training set: `DB1_B + DB2_B` (`20` identities, `enhanced` representation, `25` epochs).
- Test set: `DB3_B` (`10` unseen identities, different sensor).
- Measured result: `pair EER = 34.17%`, `pair AUC = 0.7167`, `agg EER = 27.50%`, `agg AUC = 0.7928`, `Rank-1 = 42.5%`, `infer = 0.514 ms/img`.

## 5. Key Findings & Threats to Validity

1. **Shared `skeleton` inputs outperformed `enhanced` across all 3 sensors**, likely because binary thinned ridges strip away illumination, contrast, and pressure variance when training with only 5 identities per fold.
2. **Classical minutiae matching remains stronger overall** on multi-template verification (`agg AUC = 0.947–0.984`) and closed-set Rank-1 (`87.5%–97.5%`), needs no training identities, and provides explicit geometric explainability.
3. **Siamese CNN GPU encoding is 16×–29× faster** per comparison step (`~0.5 ms/img` vs `7.6–14.4 ms/pair`).
4. **Severe data limitation:** FVC2004 B has only 10 identities per database; these results do not represent the performance ceiling of deep fingerprint encoders trained on large multi-thousand-identity corpora.
