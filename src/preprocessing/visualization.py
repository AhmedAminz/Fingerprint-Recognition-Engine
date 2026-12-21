"""Reusable Matplotlib visualizations for shared preprocessing stages."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.preprocessing.enhancement import enhanced_to_uint8
from src.preprocessing.models import STAGE_ORDER, PreprocessingResult


def render_stage_on_axis(
    ax: plt.Axes,
    result: PreprocessingResult,
    stage_name: str,
    orientation_step: int = 16,
    show_title: bool = True,
) -> None:
    """Render a single preprocessing stage cleanly onto an existing Matplotlib axis."""
    stage = result.get_stage(stage_name)
    if stage_name == "grayscale":
        ax.imshow(result.grayscale, cmap="gray", vmin=0, vmax=255)
    elif stage_name == "normalized":
        ax.imshow(result.normalized, cmap="gray")
    elif stage_name == "roi_mask":
        ax.imshow(result.grayscale, cmap="gray", vmin=0, vmax=255)
        ax.contour(result.roi_mask > 0, levels=[0.5], colors=["#00e676"], linewidths=1.2)
    elif stage_name == "orientation":
        ax.imshow(result.grayscale, cmap="gray", vmin=0, vmax=255, alpha=0.65)
        h, w = result.orientation.shape
        step = max(8, orientation_step)
        ys = np.arange(step // 2, h, step)
        xs = np.arange(step // 2, w, step)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        angles = result.orientation[yy, xx]
        mask = result.roi_mask[yy, xx] > 0
        dx = np.cos(angles) * (step * 0.42)
        dy = np.sin(angles) * (step * 0.42)
        for y0, x0, ux, uy, inside in zip(
            yy.ravel(), xx.ravel(), dx.ravel(), dy.ravel(), mask.ravel()
        ):
            if inside:
                ax.plot(
                    [x0 - ux, x0 + ux],
                    [y0 - uy, y0 + uy],
                    color="#00e5ff",
                    linewidth=1.0,
                )
    elif stage_name == "frequency":
        freq_masked = np.where(result.roi_mask > 0, result.frequency, np.nan)
        im = ax.imshow(freq_masked, cmap="viridis")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    elif stage_name == "enhanced":
        ax.imshow(enhanced_to_uint8(result.enhanced, result.roi_mask), cmap="gray", vmin=0, vmax=255)
    elif stage_name == "binary":
        ax.imshow(result.binary * 255, cmap="gray", vmin=0, vmax=255)
    elif stage_name == "skeleton":
        ax.imshow(result.skeleton * 255, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(stage.image, cmap="gray")

    if show_title:
        ax.set_title(f"{stage.title}\n({stage.elapsed_ms:.1f} ms)", fontsize=9)
    ax.axis("off")


def plot_pipeline_overview(
    result: PreprocessingResult,
    figsize: tuple[float, float] = (14.0, 8.0),
    orientation_step: int = 16,
) -> Figure:
    """Plot all 8 shared preprocessing stages in a structured 2x4 overview figure."""
    fig, axes = plt.subplots(2, 4, figsize=figsize)
    for ax, stage_name in zip(axes.ravel(), STAGE_ORDER):
        render_stage_on_axis(
            ax=ax,
            result=result,
            stage_name=stage_name,
            orientation_step=orientation_step,
            show_title=True,
        )
    fig.suptitle(
        f"Shared Preprocessing Pipeline — {result.record_id} "
        f"(config={result.config.name}, total={result.total_time_ms:.1f} ms)",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


def plot_stage_detail(
    result: PreprocessingResult,
    stage_name: str,
    figsize: tuple[float, float] = (6.0, 6.0),
    orientation_step: int = 16,
) -> Figure:
    """Plot a single preprocessing stage in detail for notebooks and UI inspection."""
    stage = result.get_stage(stage_name)
    fig, ax = plt.subplots(figsize=figsize)
    render_stage_on_axis(
        ax=ax,
        result=result,
        stage_name=stage_name,
        orientation_step=orientation_step,
        show_title=False,
    )
    ax.set_title(
        f"{result.record_id} — {stage.title}\n{stage.algorithm} ({stage.elapsed_ms:.1f} ms)",
        fontsize=10,
    )
    fig.tight_layout()
    return fig
