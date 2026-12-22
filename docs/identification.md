# Identification (1:N) (`src/classical/recognition.py`)

> **Status:** Milestone **M4** completed. Formal evaluation (Rank-1, Rank-5, CMC, FPIR, FNIR, open-set curves) is implemented in **M5**.

## 1. Workflow

`identify_probe(probe, gallery_templates, mode=..., threshold=..., ...)` searches an entire single-database gallery and ranks candidate identities.

1. **Namespace guard:** Rejects galleries mixing multiple databases and probe/gallery database mismatches.
2. **Identity-level scoring:** Compares the probe against every enrolled template, aggregates per `identity_id` via `"max"` (default), `"mean"`, or `"top_2_mean"`, and retains the best `MatchResult` per identity.
3. **Deterministic ranking:** Sorts candidates by `(-similarity_score, -matched_minutiae, identity_id)`.
4. **Operating modes:**
   - **Closed-set (`mode="closed_set"`):** Always returns rank-1 candidate identity.
   - **Open-set (`mode="open_set"`):** Requires `threshold`; returns `"Unknown"` (`is_unknown=True`) when the rank-1 score falls below `threshold`.

## 2. Output Structure (`IdentificationResult`)

- `probe_id`, `mode`, `predicted_identity`, `is_unknown`
- `best_score` (uncalibrated `[0, 1]`), `threshold` (`None` in closed-set)
- `candidates` (tuple of `IdentityCandidate`: `rank`, `identity_id`, `similarity_score`, `matched_minutiae`, `best_gallery_id`, `num_templates`, `best_match`)
- `gallery_identities`, `gallery_templates`, `elapsed_ms`, `metadata`

## 3. Enrollment Policy

No manual enrollment or registration exists. Galleries come strictly from predefined FVC2004 B splits.

## 4. Measured Smoke Check (`DB3_B/101_5.tif`)

- Gallery: `DB3_B` impressions `1–4` (`10` identities × `4` templates = `40` templates).
- Default matcher: `hough_alignment` (`require_same_type=true`).
- Closed-set result: `predicted_identity = DB3_B/101`, `best_score = 0.345`, `elapsed_ms = 548.6 ms`.
- Open-set with high threshold (`0.95`): `predicted_identity = "Unknown"`, `is_unknown = True`.
