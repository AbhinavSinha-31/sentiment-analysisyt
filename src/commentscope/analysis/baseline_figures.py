"""Phase 4 figures, drawn only from the saved validation results (no data access).

Model colours are categorical slots 1-4 of the validated palette (light surface): pass for
lightness, chroma, CVD (worst adjacent dE 11.8) and normal vision; slots 2-4 are below 3:1
contrast, so every bar carries a direct value label and the report repeats all numbers in
tables. Colour always follows the model, never its rank.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from commentscope.analysis.plotting import (
    INK, INK_SECONDARY, SURFACE, add_caption, apply_style, save_figure,
)
from commentscope.models.baselines import DISPLAY_NAMES, MODEL_NAMES

MODEL_COLORS = {
    "majority": "#257de0",
    "vader": "#f47230",
    "tfidf_logreg": "#00b894",
    "tfidf_linear_svm": "#f2a600",
}
# Sequential single-hue ramp (blue 100 -> 650) for confusion-matrix cells.
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "cs_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"])


def _metric_comparison(results: dict[str, Any], path: Path) -> Path:
    metrics = [("macro_f1", "Macro-F1"), ("macro_recall", "Macro-recall"),
               ("accuracy", "Accuracy"), ("weighted_f1", "Weighted-F1")]
    order = list(MODEL_NAMES)[::-1]  # first model at the top
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True, sharex=True)
    for ax, (key, label) in zip(axes, metrics):
        for y, name in enumerate(order):
            m = results["models"][name]
            value = m["val"][key]
            ax.barh(y, value, height=0.5, color=MODEL_COLORS[name], zorder=2)
            ci = m["val_bootstrap_ci"].get(key)
            if ci:
                ax.plot([ci["low"], ci["high"]], [y, y], color=INK, lw=1.2, zorder=3)
                ax.plot([ci["low"]] * 2, [y - 0.12, y + 0.12], color=INK, lw=1.2, zorder=3)
                ax.plot([ci["high"]] * 2, [y - 0.12, y + 0.12], color=INK, lw=1.2, zorder=3)
            end = ci["high"] if ci else value
            ax.text(end + 0.03, y, f"{value:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_title(label, fontsize=11)
        ax.set_xlim(0, 1.0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [DISPLAY_NAMES[n] for n in order])
    fig.suptitle("Validation performance of the four tuned baselines", x=0.01, ha="left",
                 fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    add_caption(fig, "Figure 8. Validation split (n = {n:,}). Black whiskers: 95% percentile bootstrap "
                     "intervals ({b:,} resamples) for the primary metrics. Each model at its validation-selected "
                     "setting; the official test split was not used.".format(
                         n=results["split_sizes"]["val"], b=results["protocol"]["bootstrap"]["resamples"]))
    return save_figure(fig, path)


def _confusion_matrices(results: dict[str, Any], path: Path) -> Path:
    names = results["class_names"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.6))
    image = None
    for pos, (ax, model) in enumerate(zip(axes.ravel(), MODEL_NAMES)):
        cm = np.array(results["models"][model]["val"]["confusion_matrix"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        share = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        image = ax.imshow(share, cmap=SEQUENTIAL_BLUE, vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                dark = share[i, j] > 0.55
                ax.text(j, i, f"{share[i, j]:.1%}\n({int(cm[i, j]):,})", ha="center", va="center",
                        fontsize=9, color=SURFACE if dark else INK)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        if pos >= 2:
            ax.set_xlabel("Predicted class")
        if pos % 2 == 0:
            ax.set_ylabel("True class")
        else:
            ax.tick_params(labelleft=False)  # rows are shared with the left column
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(DISPLAY_NAMES[model], fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    cax = fig.add_axes((0.92, 0.25, 0.018, 0.5))
    bar = fig.colorbar(image, cax=cax)
    bar.set_label("Share of the true class", color=INK_SECONDARY)
    bar.outline.set_visible(False)
    add_caption(fig, "Figure 9. Validation confusion matrices, normalised by true class (rows sum to 100%); "
                     "counts in brackets. The diagonal is per-class recall.")
    return save_figure(fig, path)


def _per_class(results: dict[str, Any], path: Path) -> Path:
    names = results["class_names"]
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, sharex=True)
    k = len(MODEL_NAMES)
    height = 0.18
    for ax, (key, label) in zip(axes, metrics):
        for ci, cls in enumerate(names[::-1]):
            for mi, model in enumerate(MODEL_NAMES):
                y = ci + (k - 1 - mi - (k - 1) / 2) * (height + 0.02)
                v = results["models"][model]["val"]["per_class"][cls][key]
                ax.barh(y, v, height=height, color=MODEL_COLORS[model], zorder=2)
                ax.text(v + 0.012, y, f"{v:.2f}", va="center", fontsize=7.5, color=INK_SECONDARY)
        ax.set_title(label, fontsize=11)
        ax.set_xlim(0, 1.08)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), names[::-1])
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in MODEL_NAMES]
    fig.legend(handles, [DISPLAY_NAMES[m] for m in MODEL_NAMES], loc="upper left", ncol=4,
               bbox_to_anchor=(0.01, 1.0), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    add_caption(fig, "Figure 10. Validation precision, recall and F1 per class. Bars within each class follow the "
                     "legend order. Majority-class precision/recall/F1 are 0 for the classes it never predicts.")
    return save_figure(fig, path)


def _tuning(results: dict[str, Any], grid: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    selected = grid[grid["selected"]]
    # VADER
    ax = axes[0]
    v = grid[grid["model"] == "vader"]
    ax.plot(v["param_neutral_threshold"], v["val_macro_f1"], color=MODEL_COLORS["vader"], marker="o", ms=4)
    s = selected[selected["model"] == "vader"]
    ax.plot(s["param_neutral_threshold"], s["val_macro_f1"], "o", ms=11, mfc="none", mec=INK, mew=1.3)
    ax.set_title("VADER", fontsize=11)
    ax.set_xlabel("Neutral band threshold t")
    ax.set_ylabel("Validation macro-F1")
    # TF-IDF models
    styles = {"None": "-", "balanced": "--"}
    markers = {"(1, 1)": "o", "(1, 2)": "s"}
    for ax, model in zip(axes[1:], ("tfidf_logreg", "tfidf_linear_svm")):
        g = grid[grid["model"] == model].copy()
        g["param_class_weight"] = g["param_class_weight"].fillna("None").astype(str)
        for (ngram, cw), part in g.groupby(["param_ngram_range", "param_class_weight"], sort=True):
            part = part.sort_values("param_C")
            ax.plot(part["param_C"], part["val_macro_f1"], linestyle=styles.get(cw, ":"),
                    marker=markers.get(ngram, "^"), ms=4, color=MODEL_COLORS[model])
        s = selected[selected["model"] == model]
        ax.plot(s["param_C"], s["val_macro_f1"], "o", ms=11, mfc="none", mec=INK, mew=1.3)
        ax.set_xscale("log")
        c_values = sorted(g["param_C"].unique())
        ax.minorticks_off()
        ax.set_xticks(c_values, [f"{c:g}" for c in c_values])
        ax.set_xlabel("C (inverse regularisation strength, log scale)")
        ax.set_title(DISPLAY_NAMES[model], fontsize=11)
    legend = [
        Line2D([], [], color=INK_SECONDARY, linestyle="-", label="class_weight = None"),
        Line2D([], [], color=INK_SECONDARY, linestyle="--", label="class_weight = balanced"),
        Line2D([], [], color=INK_SECONDARY, marker="o", linestyle="none", label="unigrams"),
        Line2D([], [], color=INK_SECONDARY, marker="s", linestyle="none", label="uni+bigrams"),
        Line2D([], [], marker="o", ms=10, mfc="none", mec=INK, linestyle="none", label="selected"),
    ]
    fig.legend(handles=legend, loc="upper left", ncol=5, bbox_to_anchor=(0.01, 1.0), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    add_caption(fig, "Figure 11. Hyperparameter search: every grid setting was fitted on train and scored on "
                     "validation. Shared y-axis. Ringed point = selected setting (highest validation macro-F1).")
    return save_figure(fig, path)


def make_figures(results: dict[str, Any], grid: pd.DataFrame, figures_dir: Path) -> dict[str, str]:
    """Write Figures 8-11 and return ``{filename: filename}`` for the results record."""
    apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    made = {
        "fig08_baseline_comparison_val.png": _metric_comparison(results, figures_dir / "fig08_baseline_comparison_val.png"),
        "fig09_confusion_matrices_val.png": _confusion_matrices(results, figures_dir / "fig09_confusion_matrices_val.png"),
        "fig10_per_class_val.png": _per_class(results, figures_dir / "fig10_per_class_val.png"),
        "fig11_tuning_val.png": _tuning(results, grid, figures_dir / "fig11_tuning_val.png"),
    }
    return {name: path.name for name, path in made.items()}
