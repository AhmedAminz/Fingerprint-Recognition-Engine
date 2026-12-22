"""Reusable Matplotlib visualizations for verification and identification evaluation."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.stats import norm

from src.evaluation.identification import ClosedSetMetrics, OpenSetMetrics
from src.evaluation.verification import VerificationMetrics


def plot_roc_curve(
    metrics_map: Mapping[str, VerificationMetrics],
    title: str = "ROC Curve",
    figsize: tuple[float, float] = (6.2, 5.2),
) -> Figure:
    """Plot ROC curves (TAR vs FAR) for one or more configurations/databases."""
    fig, ax = plt.subplots(figsize=figsize)
    for label, m in metrics_map.items():
        order = np.argsort(m.far)
        ax.plot(m.far[order], 1.0 - m.frr[order], linewidth=1.8, label=f"{label} (AUC={m.roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Chance")
    ax.set_xlabel("False Acceptance Rate (FAR)")
    ax.set_ylabel("True Acceptance Rate (TAR = 1 - FRR)")
    ax.set_title(title)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_det_curve(
    metrics_map: Mapping[str, VerificationMetrics],
    title: str = "DET Curve (Normal Deviate Scale)",
    figsize: tuple[float, float] = (6.2, 5.2),
) -> Figure:
    """Plot Detection Error Tradeoff (DET) curves on probit scale."""
    ticks = np.array([0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80])
    tick_locs = norm.ppf(ticks)
    tick_labels = [f"{int(t * 100)}%" for t in ticks]

    fig, ax = plt.subplots(figsize=figsize)
    eps = 1e-3
    for label, m in metrics_map.items():
        far_c = np.clip(m.far, eps, 1.0 - eps)
        frr_c = np.clip(m.frr, eps, 1.0 - eps)
        ax.plot(norm.ppf(far_c), norm.ppf(frr_c), linewidth=1.8, label=f"{label} (EER={m.eer * 100:.1f}%)")
    ax.plot([norm.ppf(0.01), norm.ppf(0.8)], [norm.ppf(0.01), norm.ppf(0.8)], "--", color="gray", linewidth=0.9)
    ax.set_xticks(tick_locs)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_locs)
    ax.set_yticklabels(tick_labels)
    ax.set_xlim(norm.ppf(0.005), norm.ppf(0.85))
    ax.set_ylim(norm.ppf(0.005), norm.ppf(0.85))
    ax.set_xlabel("False Acceptance Rate (FAR)")
    ax.set_ylabel("False Rejection Rate (FRR)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_far_frr_eer(
    metrics: VerificationMetrics,
    title: str = "FAR vs FRR & EER Intersection",
    figsize: tuple[float, float] = (6.8, 4.6),
) -> Figure:
    """Plot FAR and FRR across thresholds highlighting EER and calibrated threshold."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(metrics.thresholds, metrics.far, label="FAR", color="#d32f2f", linewidth=1.8)
    ax.plot(metrics.thresholds, metrics.frr, label="FRR", color="#1976d2", linewidth=1.8)
    ax.scatter(
        [metrics.eer_threshold],
        [metrics.eer],
        color="#2e7d32",
        s=55,
        zorder=5,
        label=f"Test EER={metrics.eer * 100:.1f}% @ {metrics.eer_threshold:.3f}",
    )
    if metrics.calibrated_threshold is not None:
        ax.axvline(
            metrics.calibrated_threshold,
            color="#ff8f00",
            linestyle="--",
            linewidth=1.4,
            label=f"Val threshold={metrics.calibrated_threshold:.3f}",
        )
    ax.set_xlabel("Decision Threshold (uncalibrated similarity)")
    ax.set_ylabel("Error Rate")
    ax.set_title(title)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_score_distributions(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    threshold: float | None = None,
    title: str = "Genuine vs Impostor Score Distributions",
    bins: int = 24,
    figsize: tuple[float, float] = (6.8, 4.4),
) -> Figure:
    """Plot overlapping genuine and impostor score histograms (density-normalized)."""
    fig, ax = plt.subplots(figsize=figsize)
    all_s = np.concatenate([genuine_scores, impostor_scores])
    rng = (float(np.min(all_s)), float(np.max(all_s)))
    ax.hist(impostor_scores, bins=bins, range=rng, density=True, alpha=0.55, color="#d32f2f", label=f"Impostor (n={len(impostor_scores)})")
    ax.hist(genuine_scores, bins=bins, range=rng, density=True, alpha=0.55, color="#1976d2", label=f"Genuine (n={len(genuine_scores)})")
    if threshold is not None:
        ax.axvline(threshold, color="#ff8f00", linestyle="--", linewidth=1.6, label=f"Threshold={threshold:.3f}")
    ax.set_xlabel("Similarity Score (uncalibrated)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_cmc_curve(
    metrics_map: Mapping[str, ClosedSetMetrics],
    title: str = "Cumulative Matching Characteristic (CMC)",
    figsize: tuple[float, float] = (6.6, 4.6),
) -> Figure:
    """Plot CMC curves alongside the random-guessing baseline for small galleries."""
    fig, ax = plt.subplots(figsize=figsize)
    max_k = 1
    for label, m in metrics_map.items():
        ranks = np.arange(1, len(m.cmc) + 1)
        max_k = max(max_k, len(m.cmc))
        ax.plot(ranks, m.cmc * 100.0, marker="o", linewidth=1.8, label=f"{label} (R1={m.rank1 * 100:.1f}%)")
    if max_k > 1:
        rand_ranks = np.arange(1, max_k + 1)
        ax.plot(rand_ranks, (rand_ranks / max_k) * 100.0, "--", color="gray", linewidth=1.0, label=f"Chance (N={max_k})")
    ax.set_xlabel("Rank k")
    ax.set_ylabel("Identification Accuracy (%)")
    ax.set_xticks(np.arange(1, max_k + 1))
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_open_set_curve(
    metrics_map: Mapping[str, OpenSetMetrics],
    title: str = "Open-Set Identification (FPIR vs FNIR)",
    figsize: tuple[float, float] = (6.4, 4.8),
) -> Figure:
    """Plot open-set FPIR vs FNIR trade-off curves."""
    fig, ax = plt.subplots(figsize=figsize)
    for label, m in metrics_map.items():
        order = np.argsort(m.fpir)
        ax.plot(m.fpir[order] * 100.0, m.fnir[order] * 100.0, linewidth=1.8, label=label)
        if m.fpir_at_calibrated is not None and m.fnir_at_calibrated is not None:
            ax.scatter(
                [m.fpir_at_calibrated * 100.0],
                [m.fnir_at_calibrated * 100.0],
                s=45,
                zorder=5,
            )
    ax.set_xlabel("False Positive Identification Rate — FPIR (%)")
    ax.set_ylabel("False Negative Identification Rate — FNIR (%)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_timing_comparison(
    labels: list[str],
    times_ms: list[float],
    ylabel: str = "Mean Time (ms)",
    title: str = "Processing Time Comparison",
    figsize: tuple[float, float] = (6.4, 4.2),
) -> Figure:
    """Simple bar chart comparing mean processing times across engines or datasets."""
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(labels, times_ms, color="#2b5c8f", alpha=0.88)
    for bar, val in zip(bars, times_ms):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.1f} ms", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    return fig
