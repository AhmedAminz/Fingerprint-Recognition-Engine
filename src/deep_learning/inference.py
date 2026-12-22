"""Embedding extraction, similarity matrices, and recognition helpers for Siamese CNN."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.classical.recognition import aggregate_template_scores
from src.classical.recognition_models import UNKNOWN_IDENTITY, AggregationStrategy
from src.deep_learning.datasets import PreprocessedSample
from src.deep_learning.models import SiameseNetwork, SimilarityMetric, embedding_similarity


def extract_embeddings(
    model: SiameseNetwork,
    samples: Sequence[PreprocessedSample],
    device: torch.device | str = "cpu",
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    """Encode a sequence of preprocessed fingerprint samples into ``(N, D)`` embeddings.

    Returns:
        Tuple of ``(embeddings_np, mean_inference_ms_per_image)``.
    """
    if not samples:
        raise ValueError("samples must be non-empty.")
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    all_embs: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            batch = np.stack([s.image[None, ...] for s in chunk], axis=0)
            tensor = torch.from_numpy(batch).to(dev)
            emb = model.encode(tensor)
            all_embs.append(emb.detach().cpu().numpy().astype(np.float32))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    embeddings = np.vstack(all_embs)
    return embeddings, elapsed_ms / float(len(samples))


def compute_similarity_matrix(
    embeddings: np.ndarray,
    metric: SimilarityMetric = "cosine",
) -> np.ndarray:
    """Compute an ``(N, N)`` higher-is-better similarity matrix from embeddings."""
    t = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
    if metric == "cosine":
        normed = F.normalize(t, p=2, dim=1, eps=1e-8)
        cos = normed @ normed.T
        sim = 0.5 * (cos + 1.0)
        return np.clip(sim.numpy(), 0.0, 1.0).astype(np.float32)
    if metric == "euclidean":
        dists = torch.cdist(t, t, p=2)
        sim = 1.0 / (1.0 + dists)
        return np.clip(sim.numpy(), 0.0, 1.0).astype(np.float32)
    raise ValueError(f"Unsupported similarity metric {metric!r}. Expected 'cosine' or 'euclidean'.")


def verify_embedding(
    probe_embedding: np.ndarray,
    claimed_identity: str,
    gallery_embeddings: np.ndarray,
    gallery_identities: Sequence[str],
    threshold: float,
    metric: SimilarityMetric = "cosine",
    aggregation: AggregationStrategy = "max",
) -> dict[str, Any]:
    """Perform 1:1 verification using embedding similarity against enrolled identity."""
    t0 = time.perf_counter()
    enrolled = [
        gallery_embeddings[i]
        for i, ident in enumerate(gallery_identities)
        if ident == claimed_identity
    ]
    if not enrolled:
        raise KeyError(f"Claimed identity {claimed_identity!r} not found in gallery.")
    scores = [embedding_similarity(probe_embedding, g_emb, metric=metric) for g_emb in enrolled]
    agg = aggregate_template_scores(scores, strategy=aggregation)
    return {
        "claimed_identity": claimed_identity,
        "similarity_score": round(agg, 6),
        "threshold": round(float(threshold), 6),
        "accepted": bool(agg >= threshold),
        "metric": metric,
        "aggregation": aggregation,
        "num_enrolled_templates": len(enrolled),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def identify_embedding(
    probe_embedding: np.ndarray,
    gallery_embeddings: np.ndarray,
    gallery_identities: Sequence[str],
    mode: str = "open_set",
    threshold: float | None = None,
    metric: SimilarityMetric = "cosine",
    aggregation: AggregationStrategy = "max",
    top_k: int | None = None,
) -> dict[str, Any]:
    """Perform 1:N closed-set or open-set identification using embedding similarity."""
    if mode == "open_set" and threshold is None:
        raise ValueError("threshold must be provided in 'open_set' mode.")
    t0 = time.perf_counter()
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for emb, ident in zip(gallery_embeddings, gallery_identities):
        grouped[ident].append(emb)

    ranked: list[tuple[str, float, int]] = []
    for ident, embs in sorted(grouped.items()):
        scores = [embedding_similarity(probe_embedding, g_emb, metric=metric) for g_emb in embs]
        agg = aggregate_template_scores(scores, strategy=aggregation)
        ranked.append((ident, agg, len(embs)))
    ranked.sort(key=lambda item: (-item[1], item[0]))

    best_ident, best_score, _ = ranked[0]
    if mode == "open_set" and best_score < float(threshold):  # type: ignore[arg-type]
        predicted = UNKNOWN_IDENTITY
        is_unknown = True
    else:
        predicted = best_ident
        is_unknown = False

    if top_k is not None and top_k > 0:
        ranked = ranked[:top_k]

    return {
        "mode": mode,
        "predicted_identity": predicted,
        "is_unknown": is_unknown,
        "best_score": round(best_score, 6),
        "threshold": None if threshold is None else round(float(threshold), 6),
        "metric": metric,
        "aggregation": aggregation,
        "candidates": [
            {
                "rank": idx + 1,
                "identity_id": ident,
                "similarity_score": round(score, 6),
                "num_templates": cnt,
            }
            for idx, (ident, score, cnt) in enumerate(ranked)
        ],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
