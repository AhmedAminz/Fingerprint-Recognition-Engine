"""Classical minutiae matchers: baseline centroid, Hough alignment, and edge-seeded RANSAC."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from src.classical.matching_models import MatcherConfig, MatchPair, MatchResult, RigidTransform
from src.classical.models import FingerprintTemplate


def _wrap_angle_rad(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) into ``[-pi, pi)``."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _angular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest absolute angular difference in degrees within ``[0, 180]``."""
    return np.degrees(np.abs(_wrap_angle_rad(a - b)))


def _compute_similarity_score(
    matched_pairs: tuple[MatchPair, ...],
    probe_count: int,
    gallery_count: int,
    cfg: MatcherConfig,
) -> float:
    """Compute an uncalibrated similarity score in ``[0, 1]`` from matched pairs."""
    if probe_count <= 0 or gallery_count <= 0 or not matched_pairs:
        return 0.0

    if cfg.require_same_type:
        eff_matches = float(len(matched_pairs))
    else:
        eff_matches = sum(
            1.0 if p.same_type else float(cfg.type_mismatch_weight) for p in matched_pairs
        )

    if cfg.score_mode == "geom_mean":
        denom = float(np.sqrt(probe_count * gallery_count))
    elif cfg.score_mode == "dice":
        denom = 0.5 * float(probe_count + gallery_count)
    elif cfg.score_mode == "min_norm":
        denom = float(min(probe_count, gallery_count))
    else:
        raise ValueError(
            f"Unsupported score_mode {cfg.score_mode!r}. Expected 'geom_mean', 'dice', or 'min_norm'."
        )
    return float(np.clip(eff_matches / max(denom, 1e-6), 0.0, 1.0))


def _greedy_one_to_one_match(
    probe_pts: np.ndarray,
    probe_ori: np.ndarray,
    probe_types: np.ndarray,
    gallery_pts: np.ndarray,
    gallery_ori: np.ndarray,
    gallery_types: np.ndarray,
    transform: RigidTransform,
    cfg: MatcherConfig,
) -> tuple[MatchPair, ...]:
    """Match transformed probe minutiae to gallery minutiae with strict 1-to-1 assignment."""
    if len(probe_pts) == 0 or len(gallery_pts) == 0:
        return ()

    p_trans = transform.apply_points(probe_pts)
    p_rot_ori = transform.apply_orientations(probe_ori)

    dx = p_trans[:, 0:1] - gallery_pts[None, :, 0]
    dy = p_trans[:, 1:2] - gallery_pts[None, :, 1]
    dist_mat = np.hypot(dx, dy)
    ang_mat = _angular_diff_deg(p_rot_ori[:, None], gallery_ori[None, :])
    same_type_mat = probe_types[:, None] == gallery_types[None, :]

    valid = (dist_mat <= cfg.dist_tol) & (ang_mat <= cfg.angle_tol_deg)
    if cfg.require_same_type:
        valid &= same_type_mat

    p_idxs, g_idxs = np.nonzero(valid)
    if len(p_idxs) == 0:
        return ()

    dists = dist_mat[p_idxs, g_idxs]
    angs = ang_mat[p_idxs, g_idxs]
    # Rank tightest geometric + angular correspondences first; slightly favor same type.
    type_penalty = np.where(same_type_mat[p_idxs, g_idxs], 0.0, 0.25)
    costs = (dists / max(cfg.dist_tol, 1e-6)) + (angs / max(cfg.angle_tol_deg, 1e-6)) + type_penalty
    order = np.argsort(costs)

    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs: list[MatchPair] = []
    for k in order.tolist():
        pi = int(p_idxs[k])
        gi = int(g_idxs[k])
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        pairs.append(
            MatchPair(
                probe_idx=pi,
                gallery_idx=gi,
                spatial_dist=float(dists[k]),
                angle_diff_deg=float(angs[k]),
                same_type=bool(same_type_mat[pi, gi]),
            )
        )
    return tuple(pairs)


def _fit_rigid_kabsch(src: np.ndarray, dst: np.ndarray) -> RigidTransform | None:
    """Compute least-squares 2-D rigid transform mapping ``src`` to ``dst`` (no reflection)."""
    if len(src) < 2:
        return None
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    s_c = src - src_mean
    d_c = dst - dst_mean

    cov = s_c.T @ d_c
    u, _, vt = np.linalg.svd(cov)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T

    angle = float(np.arctan2(rot[1, 0], rot[0, 0]))
    t = dst_mean - (rot @ src_mean)
    return RigidTransform(rotation_rad=angle, tx=float(t[0]), ty=float(t[1]))


def _refine_hypothesis(
    probe_pts: np.ndarray,
    probe_ori: np.ndarray,
    probe_types: np.ndarray,
    gallery_pts: np.ndarray,
    gallery_ori: np.ndarray,
    gallery_types: np.ndarray,
    init_transform: RigidTransform,
    cfg: MatcherConfig,
) -> tuple[RigidTransform, tuple[MatchPair, ...]]:
    """Iteratively match and refine a rigid transform using Kabsch SVD."""
    best_t = init_transform
    best_pairs = _greedy_one_to_one_match(
        probe_pts, probe_ori, probe_types, gallery_pts, gallery_ori, gallery_types, best_t, cfg
    )
    if len(best_pairs) < 2:
        return best_t, best_pairs

    max_rot_rad = np.radians(cfg.max_rotation_deg)
    curr_t = best_t
    for _ in range(max(0, cfg.refine_iterations)):
        curr_pairs = _greedy_one_to_one_match(
            probe_pts, probe_ori, probe_types, gallery_pts, gallery_ori, gallery_types, curr_t, cfg
        )
        if len(curr_pairs) < 2:
            break
        src = probe_pts[[p.probe_idx for p in curr_pairs]]
        dst = gallery_pts[[p.gallery_idx for p in curr_pairs]]
        refined = _fit_rigid_kabsch(src, dst)
        if refined is None or abs(_wrap_angle_rad(refined.rotation_rad)) > max_rot_rad:
            break
        refined_pairs = _greedy_one_to_one_match(
            probe_pts, probe_ori, probe_types, gallery_pts, gallery_ori, gallery_types, refined, cfg
        )
        if len(refined_pairs) > len(best_pairs) or (
            len(refined_pairs) == len(best_pairs)
            and sum(p.spatial_dist for p in refined_pairs)
            < sum(p.spatial_dist for p in best_pairs)
        ):
            best_t = refined
            best_pairs = refined_pairs
            curr_t = refined
        else:
            break
    return best_t, best_pairs


def _extract_arrays(
    template: FingerprintTemplate,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return template.coordinates(), template.orientations(), template.types()


def _empty_result(
    matcher_name: str,
    probe: FingerprintTemplate,
    gallery: FingerprintTemplate,
    elapsed_ms: float,
    metadata: dict,
) -> MatchResult:
    return MatchResult(
        matcher_name=matcher_name,
        probe_id=probe.template_id,
        gallery_id=gallery.template_id,
        similarity_score=0.0,
        num_matched=0,
        probe_count=probe.num_minutiae,
        gallery_count=gallery.num_minutiae,
        transform=None,
        matched_pairs=(),
        elapsed_ms=elapsed_ms,
        metadata=metadata,
    )


def match_baseline_centroid(
    probe: FingerprintTemplate,
    gallery: FingerprintTemplate,
    config: MatcherConfig | None = None,
) -> MatchResult:
    """Baseline translation-only matcher aligning probe and gallery minutiae centroids."""
    cfg = config or MatcherConfig()
    t0 = time.perf_counter()
    p_pts, p_ori, p_types = _extract_arrays(probe)
    g_pts, g_ori, g_types = _extract_arrays(gallery)
    if len(p_pts) == 0 or len(g_pts) == 0:
        return _empty_result(
            "baseline_centroid", probe, gallery, (time.perf_counter() - t0) * 1000.0, {"reason": "empty_template"}
        )

    shift = np.mean(g_pts, axis=0) - np.mean(p_pts, axis=0)
    transform = RigidTransform(rotation_rad=0.0, tx=float(shift[0]), ty=float(shift[1]))
    pairs = _greedy_one_to_one_match(p_pts, p_ori, p_types, g_pts, g_ori, g_types, transform, cfg)
    score = _compute_similarity_score(pairs, len(p_pts), len(g_pts), cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MatchResult(
        matcher_name="baseline_centroid",
        probe_id=probe.template_id,
        gallery_id=gallery.template_id,
        similarity_score=score,
        num_matched=len(pairs),
        probe_count=len(p_pts),
        gallery_count=len(g_pts),
        transform=transform,
        matched_pairs=pairs,
        elapsed_ms=elapsed_ms,
        metadata={"score_mode": cfg.score_mode, "hypotheses_evaluated": 1},
    )


def match_hough_alignment(
    probe: FingerprintTemplate,
    gallery: FingerprintTemplate,
    config: MatcherConfig | None = None,
) -> MatchResult:
    """Rotation- and translation-aware matcher using Hough-bin voting + Kabsch refinement."""
    cfg = config or MatcherConfig()
    t0 = time.perf_counter()
    p_pts, p_ori, p_types = _extract_arrays(probe)
    g_pts, g_ori, g_types = _extract_arrays(gallery)
    if len(p_pts) == 0 or len(g_pts) == 0:
        return _empty_result(
            "hough_alignment", probe, gallery, (time.perf_counter() - t0) * 1000.0, {"reason": "empty_template"}
        )

    # Enumerate all compatible anchor pairs within rotation limit.
    dtheta = _wrap_angle_rad(g_ori[None, :] - p_ori[:, None])  # (Np, Ng)
    max_rot_rad = np.radians(cfg.max_rotation_deg)
    valid = np.abs(dtheta) <= max_rot_rad
    if cfg.require_same_type:
        valid &= p_types[:, None] == g_types[None, :]

    p_idxs, g_idxs = np.nonzero(valid)
    if len(p_idxs) == 0:
        return _empty_result(
            "hough_alignment", probe, gallery, (time.perf_counter() - t0) * 1000.0, {"hypotheses_evaluated": 0}
        )

    dts = dtheta[p_idxs, g_idxs]
    cos_t = np.cos(dts)
    sin_t = np.sin(dts)
    px = p_pts[p_idxs, 0]
    py = p_pts[p_idxs, 1]
    gx = g_pts[g_idxs, 0]
    gy = g_pts[g_idxs, 1]
    txs = gx - (cos_t * px - sin_t * py)
    tys = gy - (sin_t * px + cos_t * py)

    # Quantize (dtheta, tx, ty) into Hough accumulator bins and accumulate sums.
    a_bin_rad = np.radians(cfg.hough_angle_bin_deg)
    t_bin = cfg.hough_trans_bin_px
    ba = np.round(dts / a_bin_rad).astype(np.int32)
    bx = np.round(txs / t_bin).astype(np.int32)
    by = np.round(tys / t_bin).astype(np.int32)

    bin_keys = list(zip(ba.tolist(), bx.tolist(), by.tolist()))
    vote_counts = Counter(bin_keys)
    top_bins = [k for k, _ in vote_counts.most_common(cfg.hough_top_k)]

    # Build representative transform for each top Hough bin (mean of voting pairs).
    bin_members: dict[tuple[int, int, int], list[int]] = {k: [] for k in top_bins}
    top_set = set(top_bins)
    for idx, key in enumerate(bin_keys):
        if key in top_set:
            bin_members[key].append(idx)

    best_score = -1.0
    best_pairs: tuple[MatchPair, ...] = ()
    best_transform: RigidTransform | None = None
    best_residual = float("inf")

    for key in top_bins:
        idxs = bin_members[key]
        mean_rot = float(np.mean(dts[idxs]))
        mean_tx = float(np.mean(txs[idxs]))
        mean_ty = float(np.mean(tys[idxs]))
        init_t = RigidTransform(rotation_rad=mean_rot, tx=mean_tx, ty=mean_ty)
        t_ref, pairs = _refine_hypothesis(
            p_pts, p_ori, p_types, g_pts, g_ori, g_types, init_t, cfg
        )
        score = _compute_similarity_score(pairs, len(p_pts), len(g_pts), cfg)
        residual = sum(p.spatial_dist for p in pairs)
        if score > best_score or (score == best_score and residual < best_residual):
            best_score = score
            best_pairs = pairs
            best_transform = t_ref
            best_residual = residual

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MatchResult(
        matcher_name="hough_alignment",
        probe_id=probe.template_id,
        gallery_id=gallery.template_id,
        similarity_score=max(0.0, best_score),
        num_matched=len(best_pairs),
        probe_count=len(p_pts),
        gallery_count=len(g_pts),
        transform=best_transform,
        matched_pairs=best_pairs,
        elapsed_ms=elapsed_ms,
        metadata={
            "score_mode": cfg.score_mode,
            "anchor_votes": int(len(p_idxs)),
            "hypotheses_evaluated": int(len(top_bins)),
            "top_bin_votes": int(vote_counts[top_bins[0]]),
        },
    )


def _extract_edges(
    pts: np.ndarray,
    ori: np.ndarray,
    types: np.ndarray,
    min_len: float,
    max_len: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build directed pairwise geometric edge descriptors within ``[min_len, max_len]``."""
    n = len(pts)
    if n < 2:
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_f = np.zeros((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f, empty_f, np.zeros((0, 2), dtype=np.int8)

    i_idx, j_idx = np.triu_indices(n, k=1)
    dx = pts[j_idx, 0] - pts[i_idx, 0]
    dy = pts[j_idx, 1] - pts[i_idx, 1]
    lengths = np.hypot(dx, dy)
    keep = (lengths >= min_len) & (lengths <= max_len)
    i_idx, j_idx, lengths = i_idx[keep], j_idx[keep], lengths[keep]
    edge_angle = np.arctan2(dy[keep], dx[keep])
    rel_a1 = _wrap_angle_rad(ori[i_idx] - edge_angle)
    rel_a2 = _wrap_angle_rad(ori[j_idx] - edge_angle)
    edge_types = np.column_stack([types[i_idx], types[j_idx]]).astype(np.int8)
    return i_idx, j_idx, lengths, rel_a1, rel_a2, edge_types


def match_ransac_edge(
    probe: FingerprintTemplate,
    gallery: FingerprintTemplate,
    config: MatcherConfig | None = None,
) -> MatchResult:
    """Rotation-aware matcher using edge-seeded RANSAC and Kabsch rigid refinement."""
    cfg = config or MatcherConfig()
    t0 = time.perf_counter()
    p_pts, p_ori, p_types = _extract_arrays(probe)
    g_pts, g_ori, g_types = _extract_arrays(gallery)
    if len(p_pts) < 2 or len(g_pts) < 2:
        return _empty_result(
            "ransac_edge", probe, gallery, (time.perf_counter() - t0) * 1000.0, {"reason": "insufficient_minutiae"}
        )

    pi, pj, p_len, p_a1, p_a2, p_et = _extract_edges(
        p_pts, p_ori, p_types, cfg.ransac_edge_len_min, cfg.ransac_edge_len_max
    )
    gi, gj, g_len, g_a1, g_a2, g_et = _extract_edges(
        g_pts, g_ori, g_types, cfg.ransac_edge_len_min, cfg.ransac_edge_len_max
    )
    if len(p_len) == 0 or len(g_len) == 0:
        return _empty_result(
            "ransac_edge", probe, gallery, (time.perf_counter() - t0) * 1000.0, {"reason": "no_valid_edges"}
        )

    # Sort gallery edges by length for fast binary-search pairing.
    g_order = np.argsort(g_len)
    g_len_s = g_len[g_order]
    rng = np.random.default_rng(cfg.seed)
    sample_order = rng.permutation(len(p_len))

    max_rot_rad = np.radians(cfg.max_rotation_deg)
    edge_ang_tol = cfg.ransac_edge_angle_tol_deg
    best_score = -1.0
    best_pairs: tuple[MatchPair, ...] = ()
    best_transform: RigidTransform | None = None
    best_residual = float("inf")
    hypotheses = 0

    for p_eidx in sample_order.tolist():
        if hypotheses >= cfg.ransac_max_iterations:
            break
        pl = float(p_len[p_eidx])
        lo = int(np.searchsorted(g_len_s, pl - cfg.ransac_edge_len_tol, side="left"))
        hi = int(np.searchsorted(g_len_s, pl + cfg.ransac_edge_len_tol, side="right"))
        if lo >= hi:
            continue

        cand_g = g_order[lo:hi]
        ang_ok = (
            (_angular_diff_deg(p_a1[p_eidx], g_a1[cand_g]) <= edge_ang_tol)
            & (_angular_diff_deg(p_a2[p_eidx], g_a2[cand_g]) <= edge_ang_tol)
        )
        if cfg.require_same_type:
            ang_ok &= (p_et[p_eidx, 0] == g_et[cand_g, 0]) & (p_et[p_eidx, 1] == g_et[cand_g, 1])

        matched_g = cand_g[ang_ok]
        if len(matched_g) == 0:
            continue

        # Test up to 3 compatible gallery edges per sampled probe edge.
        for g_eidx in matched_g[:3].tolist():
            if hypotheses >= cfg.ransac_max_iterations:
                break
            src = np.array([p_pts[pi[p_eidx]], p_pts[pj[p_eidx]]], dtype=np.float32)
            dst = np.array([g_pts[gi[g_eidx]], g_pts[gj[g_eidx]]], dtype=np.float32)
            init_t = _fit_rigid_kabsch(src, dst)
            if init_t is None or abs(_wrap_angle_rad(init_t.rotation_rad)) > max_rot_rad:
                continue
            hypotheses += 1
            t_ref, pairs = _refine_hypothesis(
                p_pts, p_ori, p_types, g_pts, g_ori, g_types, init_t, cfg
            )
            score = _compute_similarity_score(pairs, len(p_pts), len(g_pts), cfg)
            residual = sum(p.spatial_dist for p in pairs)
            if score > best_score or (score == best_score and residual < best_residual):
                best_score = score
                best_pairs = pairs
                best_transform = t_ref
                best_residual = residual

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MatchResult(
        matcher_name="ransac_edge",
        probe_id=probe.template_id,
        gallery_id=gallery.template_id,
        similarity_score=max(0.0, best_score),
        num_matched=len(best_pairs),
        probe_count=len(p_pts),
        gallery_count=len(g_pts),
        transform=best_transform,
        matched_pairs=best_pairs,
        elapsed_ms=elapsed_ms,
        metadata={
            "score_mode": cfg.score_mode,
            "hypotheses_evaluated": int(hypotheses),
            "probe_edges": int(len(p_len)),
            "gallery_edges": int(len(g_len)),
        },
    )


def match_templates(
    probe: FingerprintTemplate,
    gallery: FingerprintTemplate,
    config: MatcherConfig | None = None,
    method: str = "hough_alignment",
) -> MatchResult:
    """Unified dispatcher for classical minutiae matching algorithms."""
    if method == "baseline_centroid":
        return match_baseline_centroid(probe, gallery, config)
    if method == "hough_alignment":
        return match_hough_alignment(probe, gallery, config)
    if method == "ransac_edge":
        return match_ransac_edge(probe, gallery, config)
    raise ValueError(
        f"Unknown matcher method {method!r}. Expected 'baseline_centroid', 'hough_alignment', or 'ransac_edge'."
    )
