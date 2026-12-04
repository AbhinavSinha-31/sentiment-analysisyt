"""Final holdout figures (12-15), drawn only from the saved final results (no data access).

Split colours are the validated split slots used since Phase 2 (val #f47230, test #00b894;
both below 3:1 contrast on white), so every bar carries a direct value label and the report
repeats every number in tables. Confusion matrices use the Phase 4 sequential blue ramp.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from commentscope.analysis.baseline_figures import SEQUENTIAL_BLUE
from commentscope.analysis.plotting import (
    INK, INK_SECONDARY, SPLIT_COLORS, SURFACE, add_caption, apply_style, save_figure,
)

TITLE_PREFIX = "Final holdout results"
OVERALL = [("macro_f1", "Macro-F1"), ("macro_recall", "Macro-recall"),
           ("accuracy", "Accuracy"), ("weighted_f1", "Weighted-F1")]


def _whisker(ax, lo: float, hi: float, y: float, cap: float = 0.08) -> None:
    ax.plot([lo, hi], [y, y], color=INK, lw=1.1, zorder=3)
    for x in (lo, hi):
        ax.plot([x, x], [y - cap, y + cap], color=INK, lw=1.1, zorder=3)


def _confusion(results: dict[str, Any], path: Path) -> Path:
    names = results["class_names"]
    panels = [("validation_reproduced", f"Validation (n = {results['validation_reproduced']['n']:,})"),
              ("test", f"Test, final holdout (n = {results['test']['n']:,})")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    image = None
    for pos, (ax, (key, title)) in enumerate(zip(axes, panels)):
        cm = np.array(results[key]["confusion_matrix"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        share = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        image = ax.imshow(share, cmap=SEQUENTIAL_BLUE, vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{share[i, j]:.1%}\n({int(cm[i, j]):,})", ha="center", va="center",
                        fontsize=9, color=SURFACE if share[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted class")
        if pos == 0:
            ax.set_ylabel("True class")
        else:
            ax.tick_params(labelleft=False)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=11)
    fig.suptitle(f"{TITLE_PREFIX}: TF-IDF + Linear SVM confusion matrices", x=0.01, ha="left",
                 fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 0.9, 0.93))
    cax = fig.add_axes((0.92, 0.22, 0.018, 0.56))
    bar = fig.colorbar(image, cax=cax)
    bar.set_label("Share of the true class", color=INK_SECONDARY)
    bar.outline.set_visible(False)
    add_caption(fig, "Figure 12. Rows normalised by true class (diagonal = per-class recall); counts in brackets. "
                     "Same fixed model on both splits; the test split was evaluated once.")
    return save_figure(fig, path)


def _metrics(results: dict[str, Any], path: Path) -> Path:
    names = results["class_names"]
    splits = [("validation_reproduced", "Validation", SPLIT_COLORS["val"]),
              ("test", "Test (final holdout)", SPLIT_COLORS["test"])]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharex=True,
                             gridspec_kw={"width_ratios": [4, 3, 3]})
    h = 0.36
    panels = [(axes[0], "Overall", [(k, lbl, None) for k, lbl in OVERALL]),
              (axes[1], "Per-class recall", [(c, c, "recall") for c in names]),
              (axes[2], "Per-class precision", [(c, c, "precision") for c in names])]
    for ax, title, rows in panels:
        rows = rows[::-1]
        for y, (key, _, per_class_metric) in enumerate(rows):
            for s, (split, _, color) in enumerate(splits):
                yy = y + (h / 2 if s == 0 else -h / 2)
                r = results[split]
                if per_class_metric is None:
                    v, ci = r[key], r["bootstrap_ci"][key]
                else:
                    v = r["per_class"][key][per_class_metric]
                    ci = r["bootstrap_ci"]["per_class"][key][per_class_metric]
                ax.barh(yy, v, height=h * 0.92, color=color, zorder=2)
                _whisker(ax, ci["low"], ci["high"], yy)
                ax.text(ci["high"] + 0.02, yy, f"{v:.3f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(rows)), [lbl for _, lbl, _ in rows])
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, 1.0)
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in splits]
    fig.legend(handles, [lbl for _, lbl, _ in splits], loc="upper left", ncol=2,
               bbox_to_anchor=(0.01, 1.0), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    b = results["evaluation_config"]["bootstrap"]
    add_caption(fig, f"Figure 13. {TITLE_PREFIX}. Validation versus test for the fixed model. Whiskers: 95% "
                     f"percentile bootstrap intervals ({b['resamples']:,} resamples per split). In each pair the "
                     "upper bar is validation.")
    return save_figure(fig, path)


def _distribution(results: dict[str, Any], path: Path) -> Path:
    names = results["class_names"]
    dist = results["class_distribution"]
    rows = [("train", "Train (true)"), ("val", "Validation (true)"), ("test", "Test (true)"),
            ("test_predicted", "Test (predicted)")]
    fig, ax = plt.subplots(figsize=(9.6, 3.2))
    width = 0.8 / len(rows)
    for r, (key, label) in enumerate(rows):
        counts = np.array([dist[key][c] for c in names], dtype=float)
        shares = counts / counts.sum()
        x = np.arange(len(names)) + (r - (len(rows) - 1) / 2) * width
        color = {"train": SPLIT_COLORS["train"], "val": SPLIT_COLORS["val"],
                 "test": SPLIT_COLORS["test"]}.get(key)
        kwargs = {"color": color} if color else {"color": SURFACE, "edgecolor": SPLIT_COLORS["test"],
                                                 "hatch": "////", "linewidth": 1.0}
        ax.bar(x, shares, width=width * 0.9, label=label, zorder=2, **kwargs)
        for xi, v in zip(x, shares):
            ax.text(xi, v + 0.01, f"{v:.1%}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Share of rows")
    ax.set_ylim(0, 0.62)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0, 1.14))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    add_caption(fig, "Figure 14. Class mix of each split and of the model's test predictions (hatched). "
                     "Test labels were read only for this single final evaluation.")
    return save_figure(fig, path)


def _slices(results: dict[str, Any], path: Path) -> Path:
    rows = [r for r in results["slices"]["test"] if r["n"] > 0]
    overall = results["test"]["macro_f1"]
    labels = [("All test rows" if r["group"] == "all"
               else f"{r['group']}: {r['value'].replace('-1000', '+')}") for r in rows]
    fig, ax = plt.subplots(figsize=(9.6, 0.34 * len(rows) + 1.4))
    ys = np.arange(len(rows))[::-1]
    label_x = max(r["macro_f1"] for r in rows) + 0.03   # one label column, clear of the reference line
    for y, r in zip(ys, rows):
        ax.barh(y, r["macro_f1"], height=0.6, color=SPLIT_COLORS["test"], zorder=2)
        ax.text(label_x, y, f"{r['macro_f1']:.3f}   n = {r['n']:,}", va="center", fontsize=8, color=INK)
    ax.axvline(overall, color=INK_SECONDARY, lw=1.0, ls="--", zorder=1)
    ax.set_yticks(ys, labels, fontsize=8.5)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Test macro-F1 within the slice")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{TITLE_PREFIX}: test macro-F1 by diagnostic slice", loc="left", fontsize=11)
    fig.tight_layout()
    add_caption(fig, "Figure 15. Slices predeclared from the Phase 2 EDA, reported for explanation only "
                     "(nothing was changed in response). Dashed line: overall test macro-F1. Small slices are "
                     "noisy; see n.")
    return save_figure(fig, path)


def make_final_figures(results: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    """Write Figures 12-15 and return ``{filename: filename}``."""
    apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    made = [
        _confusion(results, figures_dir / "fig12_confusion_val_test.png"),
        _metrics(results, figures_dir / "fig13_metrics_val_vs_test.png"),
        _distribution(results, figures_dir / "fig14_class_distribution_test.png"),
        _slices(results, figures_dir / "fig15_test_slices.png"),
    ]
    return {p.name: p.name for p in made}
