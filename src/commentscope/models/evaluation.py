"""Classification metrics, confusion matrices and bootstrap confidence intervals.

All metrics derive from one confusion matrix, which keeps the bootstrap fast and makes
every number traceable to counts. Primary metrics: macro-F1 and macro-recall (TweetEval's
official sentiment metric is macro-recall). Secondary: accuracy, weighted-F1, per-class
precision/recall/F1. Undefined ratios (0/0) are reported as 0, as scikit-learn does with
``zero_division=0``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import classification_report


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) and (min(y_true.min(), y_pred.min()) < 0
                        or max(y_true.max(), y_pred.max()) >= n_classes):
        raise ValueError("labels must be in [0, n_classes)")
    return np.bincount(y_true * n_classes + y_pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def metrics_from_confusion(cm: np.ndarray, class_names: Sequence[str]) -> dict[str, Any]:
    cm = np.asarray(cm)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = _safe_div(tp, predicted)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    total = cm.sum()
    weights = _safe_div(support, np.full_like(support, total))
    return {
        "n": int(total),
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "macro_recall": float(recall.mean()),
        "macro_precision": float(precision.mean()),
        "weighted_f1": float((f1 * weights).sum()),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s),
                   "predicted": int(pc)}
            for name, p, r, f, s, pc in zip(class_names, precision, recall, f1, support, predicted)
        },
        "confusion_matrix": cm.astype(int).tolist(),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict[str, Any]:
    return metrics_from_confusion(confusion(y_true, y_pred, len(class_names)), class_names)


def text_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> str:
    """scikit-learn's classification report (4 decimals) for human reading."""
    return classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                 target_names=list(class_names), digits=4, zero_division=0)


def _macro_scores(cm_stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Macro-F1 and macro-recall for a stack of confusion matrices (B, K, K)."""
    tp = np.diagonal(cm_stack, axis1=1, axis2=2).astype(float)
    support = cm_stack.sum(axis=2).astype(float)
    predicted = cm_stack.sum(axis=1).astype(float)
    precision = _safe_div(tp, predicted)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return f1.mean(axis=1), recall.mean(axis=1)


def bootstrap_indices(n: int, resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def _cm_stack(y_true: np.ndarray, y_pred: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    codes = (np.asarray(y_true)[idx] * k + np.asarray(y_pred)[idx])
    offsets = np.arange(idx.shape[0])[:, None] * k * k
    counts = np.bincount((codes + offsets).ravel(), minlength=idx.shape[0] * k * k)
    return counts.reshape(idx.shape[0], k, k)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int, idx: np.ndarray,
                 confidence: float) -> dict[str, dict[str, float]]:
    """Percentile intervals for macro-F1 and macro-recall over the given resample indices."""
    f1, rec = _macro_scores(_cm_stack(y_true, y_pred, idx, n_classes))
    lo, hi = (1 - confidence) / 2, 1 - (1 - confidence) / 2
    return {
        name: {"low": float(np.quantile(v, lo)), "high": float(np.quantile(v, hi)),
               "std": float(v.std(ddof=1))}
        for name, v in (("macro_f1", f1), ("macro_recall", rec))
    }


def paired_bootstrap(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_classes: int,
                     idx: np.ndarray, confidence: float) -> dict[str, dict[str, float]]:
    """Distribution of (A - B) on identical resamples: interval and share of resamples with A > B."""
    fa, ra = _macro_scores(_cm_stack(y_true, pred_a, idx, n_classes))
    fb, rb = _macro_scores(_cm_stack(y_true, pred_b, idx, n_classes))
    lo, hi = (1 - confidence) / 2, 1 - (1 - confidence) / 2
    out = {}
    for name, d in (("macro_f1", fa - fb), ("macro_recall", ra - rb)):
        out[name] = {"mean_difference": float(d.mean()), "low": float(np.quantile(d, lo)),
                     "high": float(np.quantile(d, hi)), "share_a_better": float((d > 0).mean())}
    return out


BOOTSTRAP_CHUNK = 250


def bootstrap_confusion_stack(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int, resamples: int,
                              seed: int, chunk_size: int = BOOTSTRAP_CHUNK) -> np.ndarray:
    """Confusion matrices of ``resamples`` bootstrap resamples, shape (B, K, K).

    Indices are drawn from one seeded generator in fixed-size chunks, so memory stays bounded
    and the result depends only on (seed, resamples, chunk_size). For ``resamples <=
    chunk_size`` the draws equal ``bootstrap_indices(n, resamples, seed)``.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    parts, remaining = [], resamples
    while remaining > 0:
        m = min(chunk_size, remaining)
        parts.append(_cm_stack(y_true, y_pred, rng.integers(0, n, size=(m, n)), n_classes))
        remaining -= m
    return np.concatenate(parts, axis=0)


def metrics_from_confusion_stack(cm_stack: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised metrics for a stack of confusion matrices (B, K, K).

    Returns arrays of shape (B,) for overall metrics and (B, K) for per-class metrics.
    """
    tp = np.diagonal(cm_stack, axis1=1, axis2=2).astype(float)
    support = cm_stack.sum(axis=2).astype(float)
    predicted = cm_stack.sum(axis=1).astype(float)
    total = support.sum(axis=1, keepdims=True)
    precision = _safe_div(tp, predicted)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    weights = _safe_div(support, np.broadcast_to(total, support.shape))
    return {
        "accuracy": _safe_div(tp.sum(axis=1), total[:, 0]),
        "macro_f1": f1.mean(axis=1),
        "macro_recall": recall.mean(axis=1),
        "macro_precision": precision.mean(axis=1),
        "weighted_f1": (f1 * weights).sum(axis=1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def bootstrap_all_cis(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str], resamples: int,
                      seed: int, confidence: float) -> dict[str, Any]:
    """Percentile intervals for every overall and per-class metric."""
    stack = bootstrap_confusion_stack(y_true, y_pred, len(class_names), resamples, seed)
    m = metrics_from_confusion_stack(stack)
    lo, hi = (1 - confidence) / 2, 1 - (1 - confidence) / 2

    def ci(values: np.ndarray) -> dict[str, float]:
        return {"low": float(np.quantile(values, lo)), "high": float(np.quantile(values, hi)),
                "std": float(values.std(ddof=1))}

    out: dict[str, Any] = {k: ci(m[k]) for k in ("accuracy", "macro_f1", "macro_recall",
                                                  "macro_precision", "weighted_f1")}
    out["per_class"] = {
        name: {k: ci(m[k][:, i]) for k in ("precision", "recall", "f1")}
        for i, name in enumerate(class_names)
    }
    out["_samples"] = {k: m[k] for k in ("accuracy", "macro_f1", "macro_recall", "weighted_f1")}
    return out
