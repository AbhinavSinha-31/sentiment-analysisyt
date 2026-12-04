"""Shared figure style and palettes for report figures.

Palettes were checked with the dataviz skill's validator (light surface #ffffff):

* SPLIT_COLORS - categorical slots 1-3; pass lightness, chroma, CVD (worst all-pairs
  deltaE 12.6) and normal-vision floors. Orange/aqua are below 3:1 contrast, so every
  split figure carries a legend or direct labels and the report gives the numbers in tables.
* SENTIMENT_COLORS - diverging poles (red / blue) with a grey midpoint for neutral,
  because sentiment is a polarity. The grey intentionally fails the categorical
  chroma floor; separation passes (worst CVD deltaE 10.2, normal 17.6) and class names
  are always shown as text, so colour is never the only cue.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, deterministic rendering
import matplotlib.pyplot as plt  # noqa: E402

SPLIT_ORDER = ["train", "val", "test"]
SPLIT_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}

SENTIMENT_ORDER = ["negative", "neutral", "positive"]
SENTIMENT_COLORS = {"negative": "#ec4647", "neutral": "#8a8a8a", "positive": "#257de0"}

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

FIGURE_DPI = 200


def apply_style() -> None:
    """Set matplotlib rcParams for recessive chrome and readable type."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.labelcolor": INK_SECONDARY,
        "lines.linewidth": 2.0,
        "svg.hashsalt": "commentscope",
    })


def add_caption(fig: plt.Figure, text: str, gap_points: float = 6.0) -> None:
    """Caption below everything already drawn (axes, tick and axis labels), in secondary ink.

    The position is measured from the rendered layout, so the caption never overlaps an
    x-axis label regardless of figure height.
    """
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())  # inches
    height = fig.get_figheight()
    y = bbox.y0 / height - gap_points / 72 / height
    x = bbox.x0 / fig.get_figwidth()
    fig.text(x, y, text, ha="left", va="top", fontsize=8.5, color=INK_SECONDARY)


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save a PNG with a fixed DPI and no timestamp metadata, then close the figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=0.15,
                metadata={"Software": None})
    plt.close(fig)
    return path
