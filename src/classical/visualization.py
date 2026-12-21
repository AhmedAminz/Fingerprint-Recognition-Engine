"""Reusable Matplotlib visualizations for minutiae extraction and validation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.classical.matching_models import MatchResult
from src.classical.models import FingerprintTemplate, Minutia, ValidationResult


def _draw_minutiae(
    ax: plt.Axes,
    minutiae: list[Minutia],
    draw_orientation: bool = True,
    tick_length: float = 9.0,
    marker_size: float = 28.0,
    ending_color: str = "#ff1744",
    bifurcation_color: str = "#2979ff",
    show_legend: bool = True,
) -> None:
    endings = [m for m in minutiae if m.minutiae_type == "ending"]
    bifs = [m for m in minutiae if m.minutiae_type == "bifurcation"]

    if endings:
        xs = [m.x for m in endings]
        ys = [m.y for m in endings]
        ax.scatter(
            xs,
            ys,
            s=marker_size,
            facecolors="none",
            edgecolors=ending_color,
            linewidths=1.4,
            label=f"Endings ({len(endings)})",
            zorder=3,
        )
        if draw_orientation:
            for m in endings:
                ax.plot(
                    [m.x, m.x + tick_length * np.cos(m.orientation)],
                    [m.y, m.y + tick_length * np.sin(m.orientation)],
                    color=ending_color,
                    linewidth=1.0,
                    zorder=2,
                )

    if bifs:
        xs = [m.x for m in bifs]
        ys = [m.y for m in bifs]
        ax.scatter(
            xs,
            ys,
            s=marker_size * 1.1,
            marker="^",
            facecolors="none",
            edgecolors=bifurcation_color,
            linewidths=1.4,
            label=f"Bifurcations ({len(bifs)})",
            zorder=3,
        )
        if draw_orientation:
            for m in bifs:
                ax.plot(
                    [m.x, m.x + tick_length * np.cos(m.orientation)],
                    [m.y, m.y + tick_length * np.sin(m.orientation)],
                    color=bifurcation_color,
                    linewidth=1.0,
                    zorder=2,
                )

    if show_legend and (endings or bifs):
        ax.legend(loc="lower right", fontsize=7, framealpha=0.8)


def plot_minutiae_overlay(
    background: np.ndarray,
    minutiae: list[Minutia],
    title: str = "Minutiae Overlay",
    roi_mask: np.ndarray | None = None,
    draw_orientation: bool = True,
    figsize: tuple[float, float] = (6.0, 6.0),
) -> Figure:
    """Plot minutiae (endings & bifurcations) overlaid on a skeleton or grayscale image."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(background, cmap="gray")
    if roi_mask is not None:
        ax.contour(roi_mask > 0, levels=[0.5], colors=["#00e676"], linewidths=0.8, alpha=0.8)
    _draw_minutiae(ax, minutiae, draw_orientation=draw_orientation)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_validation_comparison(
    skeleton: np.ndarray,
    roi_mask: np.ndarray,
    candidates: list[Minutia],
    validation: ValidationResult,
    record_id: str = "",
    figsize: tuple[float, float] = (15.0, 4.8),
) -> Figure:
    """Plot skeleton, raw candidates, validated minutiae, and rejected breakdown side-by-side."""
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    bg = np.where(skeleton > 0, 220, 25).astype(np.uint8)

    # Panel 1: Thinned skeleton + ROI contour
    axes[0].imshow(bg, cmap="gray", vmin=0, vmax=255)
    axes[0].contour(roi_mask > 0, levels=[0.5], colors=["#00e676"], linewidths=0.8)
    axes[0].set_title(f"Thinned Skeleton\n{record_id}", fontsize=9)
    axes[0].axis("off")

    # Panel 2: Candidate minutiae
    axes[1].imshow(bg, cmap="gray", vmin=0, vmax=255)
    _draw_minutiae(axes[1], candidates, draw_orientation=False, marker_size=20.0)
    axes[1].set_title(f"Candidates (CN)\n({len(candidates)} total)", fontsize=9)
    axes[1].axis("off")

    # Panel 3: Validated minutiae with orientation ticks
    axes[2].imshow(bg, cmap="gray", vmin=0, vmax=255)
    axes[2].contour(roi_mask > 0, levels=[0.5], colors=["#00e676"], linewidths=0.7, alpha=0.7)
    _draw_minutiae(axes[2], validation.validated, draw_orientation=True, marker_size=26.0)
    axes[2].set_title(f"Validated\n({len(validation.validated)} kept)", fontsize=9)
    axes[2].axis("off")

    # Panel 4: Rejected minutiae colored by reason
    axes[3].imshow(bg, cmap="gray", vmin=0, vmax=255)
    reason_colors = {
        "roi_border": "#ff9100",
        "image_border": "#ff6d00",
        "spur": "#d500f9",
        "broken_ridge": "#00e5ff",
        "small_component": "#ffea00",
        "low_coherence": "#76ff03",
        "crossing_artifact": "#ff1744",
        "same_type_cluster": "#ffffff",
    }
    by_reason: dict[str, list[Minutia]] = {}
    for m, reason in validation.rejected:
        by_reason.setdefault(reason, []).append(m)
    for reason, items in sorted(by_reason.items()):
        axes[3].scatter(
            [m.x for m in items],
            [m.y for m in items],
            s=18,
            marker="x",
            color=reason_colors.get(reason, "#ff5252"),
            linewidths=1.1,
            label=f"{reason} ({len(items)})",
        )
    if by_reason:
        axes[3].legend(loc="lower right", fontsize=6.5, framealpha=0.8)
    axes[3].set_title(f"Rejected\n({len(validation.rejected)} filtered)", fontsize=9)
    axes[3].axis("off")

    fig.tight_layout()
    return fig


def plot_matched_minutiae(
    probe_bg: np.ndarray,
    gallery_bg: np.ndarray,
    probe_template: FingerprintTemplate,
    gallery_template: FingerprintTemplate,
    match_result: MatchResult,
    max_lines: int = 40,
    figsize: tuple[float, float] = (12.0, 5.5),
) -> Figure:
    """Visualize side-by-side probe and gallery minutiae with matched correspondence lines."""
    hp, wp = probe_bg.shape[:2]
    hg, wg = gallery_bg.shape[:2]
    gap = 24
    canvas_h = max(hp, hg)
    canvas_w = wp + gap + wg
    canvas = np.full((canvas_h, canvas_w), 25, dtype=np.uint8)
    canvas[:hp, :wp] = probe_bg.astype(np.uint8)
    canvas[:hg, wp + gap : wp + gap + wg] = gallery_bg.astype(np.uint8)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)

    p_coords = probe_template.coordinates()
    g_coords = gallery_template.coordinates()
    if len(p_coords) > 0:
        ax.scatter(p_coords[:, 0], p_coords[:, 1], s=18, facecolors="none", edgecolors="#90a4ae", linewidths=0.8)
    if len(g_coords) > 0:
        ax.scatter(
            g_coords[:, 0] + wp + gap,
            g_coords[:, 1],
            s=18,
            facecolors="none",
            edgecolors="#90a4ae",
            linewidths=0.8,
        )

    pairs = sorted(match_result.matched_pairs, key=lambda p: p.spatial_dist)[:max_lines]
    for pair in pairs:
        px, py = p_coords[pair.probe_idx]
        gx, gy = g_coords[pair.gallery_idx]
        color = "#00e676" if pair.same_type else "#ffea00"
        ax.plot([px, gx + wp + gap], [py, gy], color=color, linewidth=0.9, alpha=0.85)
        ax.scatter([px, gx + wp + gap], [py, gy], s=26, color=color, zorder=4)

    rot_txt = (
        f", rot={match_result.transform.rotation_deg:.1f}°"
        if match_result.transform is not None
        else ""
    )
    ax.set_title(
        f"{match_result.matcher_name}: {match_result.probe_id} vs {match_result.gallery_id}\n"
        f"score={match_result.similarity_score:.3f} (uncalibrated) | "
        f"matched={match_result.num_matched}/{match_result.probe_count}↔{match_result.gallery_count}"
        f"{rot_txt} | {match_result.elapsed_ms:.1f} ms",
        fontsize=10,
    )
    ax.axis("off")
    fig.tight_layout()
    return fig
