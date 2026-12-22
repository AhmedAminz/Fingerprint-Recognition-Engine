# Verification (1:1) (`src/classical/recognition.py`)

> **Status:** Milestone **M4** completed. Formal threshold calibration on validation data and final reporting (FAR, FRR, EER, ROC, DET) are implemented in **M5**.

## 1. Workflow

`verify_identity(probe, claimed_identity, gallery_templates, threshold, ...)` compares a single probe template against all enrolled templates belonging to `claimed_identity` within the **same FVC2004 B database namespace**.

1. **Namespace guard:** Rejects galleries mixing multiple databases and rejects probe/gallery database mismatches.
2. **Per-template matching:** Runs `match_templates(...)` against each enrolled impression of `claimed_identity` (no template merging).
3. **Score aggregation:** Supports `"max"` (default, standard FVC multi-impression rule), `"mean"`, and `"top_2_mean"`.
4. **Decision:** `accepted = (aggregated_score >= threshold)`.

## 2. Output Structure (`VerificationResult`)

- `probe_id`, `claimed_identity`
- `similarity_score` (uncalibrated `[0, 1]`, NOT a probability)
- `threshold`, `accepted`
- `aggregation`, `num_enrolled_templates`
- `best_match` (`MatchResult`, retained for visual correspondence inspection)
- `template_scores` (per-template score, matched minutiae count, elapsed ms)
- `elapsed_ms`, `metadata`

## 3. Enrollment Policy

Manual enrollment, identity creation, and registration workflows are intentionally excluded. Verification operates exclusively against predefined FVC2004 B galleries.

## 4. Measured Smoke Check (`DB3_B/101_5.tif`)

- Gallery: `DB3_B` impressions `1–4` (`4` templates for `DB3_B/101`).
- Default matcher: `hough_alignment` (`require_same_type=true`).
- Result: `similarity_score = 0.344862`, `accepted = True` at illustrative threshold `0.20`, `elapsed_ms = 56.2 ms`.
- **Note:** `0.20` is illustrative only; calibrated thresholds will be derived on validation splits in M5.
