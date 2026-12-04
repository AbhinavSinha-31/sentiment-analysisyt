"""Final, single-use holdout evaluation of the approved model on the official test split.

Everything this module does is fixed in ``configs/default.yaml`` -> ``final_evaluation``
before the test split is read. The model is loaded as saved in Phase 4 and is never
refitted, re-tuned or replaced here. Before predicting, the run checks:

* the model binary against the SHA-256 in its model card;
* the model's parameters and seed against the approved configuration;
* the model's training-data fingerprints against the current processed data;
* that re-predicting validation reproduces the Phase 4 validation metrics exactly;
* the raw test files against ``data/MANIFEST.json``, before and after.

The run refuses to execute if final results already exist, so the holdout is used once.
Diagnostic slices and the prior-shift decomposition explain the result; they are never
used to change anything.

Usage::

    python -m commentscope.models.final_eval [--config PATH] [--no-figures]
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import emoji
import numpy as np
import pandas as pd

from commentscope.config import Config, load_config
from commentscope.data.download import IntegrityError
from commentscope.data.validate import check_integrity
from commentscope.models import evaluation as E
from commentscope.models.predict import load_model, model_paths
from commentscope.models.train import RESULTS_FILENAME as VALIDATION_RESULTS, class_names
from commentscope.preprocessing import build
from commentscope.preprocessing.clean import clean_text
from commentscope.utils.io import read_json, write_json
from commentscope.utils.provenance import environment_info, sha256_file, utc_now_iso

FINAL_RESULTS_FILENAME = "final_test_results.json"
TEST_REPORT_FILENAME = "classification_report_test.txt"
PREDICTIONS_FILENAME = "test_predictions.parquet"
LABEL = "FINAL HOLDOUT RESULTS - official TweetEval test split, evaluated once"
PRIMARY = ("macro_f1", "macro_recall", "accuracy", "weighted_f1")


class FinalEvaluationError(RuntimeError):
    """The final evaluation cannot run safely (already done, or a check failed)."""


def results_path(config: Config):
    return (config.root / config.raw["final_evaluation"]["results_dir"]).resolve() / FINAL_RESULTS_FILENAME


# --- checks -------------------------------------------------------------------------
def verify_selected_model(config: Config) -> tuple[Any, dict[str, Any]]:
    """Load the approved model and confirm it is exactly the approved configuration."""
    fe = config.raw["final_evaluation"]
    pipe, card = load_model(config, fe["model"])  # raises on hash or cleaning-version mismatch
    exp = fe["expected_params"]
    params = card["params"]
    problems = []
    if list(params.get("ngram_range", [])) != list(exp["ngram_range"]):
        problems.append(f"ngram_range {params.get('ngram_range')} != {exp['ngram_range']}")
    if float(params.get("C", -1)) != float(exp["C"]):
        problems.append(f"C {params.get('C')} != {exp['C']}")
    if params.get("class_weight") != exp["class_weight"]:
        problems.append(f"class_weight {params.get('class_weight')} != {exp['class_weight']}")
    if card["seed"] != fe["expected_seed"]:
        problems.append(f"seed {card['seed']} != {fe['expected_seed']}")
    clf, vec = pipe.named_steps["clf"], pipe.named_steps.get("tfidf")
    if vec is None or tuple(vec.ngram_range) != tuple(exp["ngram_range"]):
        problems.append("fitted pipeline TF-IDF n-gram range differs from the approved one")
    if float(clf.C) != float(exp["C"]) or clf.class_weight != exp["class_weight"] or clf.random_state != fe["expected_seed"]:
        problems.append("fitted classifier parameters differ from the approved ones")

    manifest_path = build.processed_dir(config) / build.MANIFEST_FILENAME
    manifest = read_json(manifest_path)
    used = card["data_fingerprints"]["processed_files_used"]
    for name, entry in used.items():
        if manifest["outputs"][name]["sha256"] != entry["sha256"]:
            problems.append(f"model was trained on a different {name} than the current processed data")
    if card["data_fingerprints"]["processed_manifest_sha256"] != sha256_file(manifest_path):
        problems.append("processed manifest changed since the model was trained")
    if problems:
        raise FinalEvaluationError("Selected model does not match the approved configuration: " + "; ".join(problems))
    return pipe, card


def _test_raw_hashes(config: Config) -> dict[str, str]:
    return {f: sha256_file(config.dataset_dir / f) for f in ("test_text.txt", "test_labels.txt")}


# --- diagnostics --------------------------------------------------------------------
def oov_shares(pipe: Any, cleaned: list[str]) -> np.ndarray:
    """Share of each text's tokens outside the fitted vocabulary (NaN if it has no tokens)."""
    vec = pipe.named_steps["tfidf"]
    analyze, vocab = vec.build_analyzer(), vec.vocabulary_
    out = np.full(len(cleaned), np.nan)
    for i, text in enumerate(cleaned):
        tokens = analyze(text)
        if tokens:
            out[i] = sum(t not in vocab for t in tokens) / len(tokens)
    return out


def slice_masks(pipe: Any, cleaned: list[str], slice_cfg: dict[str, Any]) -> dict[tuple[str, str], np.ndarray]:
    """Boolean row masks for each diagnostic slice, keyed by (group, value)."""
    s = pd.Series(cleaned)
    masks: dict[tuple[str, str], np.ndarray] = {("all", "all rows"): np.ones(len(s), dtype=bool)}
    flags = {
        "contains emoji": s.map(lambda t: emoji.emoji_count(t) > 0).to_numpy(),
        "contains non-ASCII": s.map(lambda t: not t.isascii()).to_numpy(),
        "ends with '...'": s.str.endswith("...").to_numpy(),
    }
    for group, flag in flags.items():
        masks[(group, "yes")] = flag
        masks[(group, "no")] = ~flag
    words = s.str.split().map(len).to_numpy()
    edges = slice_cfg["word_count_bins"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        masks[("word count", f"{lo + 1}-{hi}")] = (words > lo) & (words <= hi)
    oov = oov_shares(pipe, cleaned)
    masks[("out-of-vocabulary share", "no tokens")] = np.isnan(oov)
    edges = slice_cfg["oov_share_bins"]
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        # NaN (no tokens) compares False everywhere, so those rows fall in no bin.
        in_bin = (oov <= hi) & ((oov >= lo) if i == 0 else (oov > lo))
        label = f"{lo:.0%}-{hi:.0%}" if i == 0 else f">{lo:.0%}-{hi:.0%}"
        masks[("out-of-vocabulary share", label)] = in_bin
    return masks


def slice_metrics(y: np.ndarray, pred: np.ndarray, masks: dict[tuple[str, str], np.ndarray],
                  names: list[str]) -> list[dict[str, Any]]:
    rows = []
    for (group, value), mask in masks.items():
        n = int(mask.sum())
        row: dict[str, Any] = {"group": group, "value": value, "n": n, "share": n / len(y) if len(y) else 0.0}
        if n:
            m = E.evaluate(y[mask], pred[mask], names)
            row.update({k: m[k] for k in ("accuracy", "macro_f1", "macro_recall")})
            row["recall"] = {c: m["per_class"][c]["recall"] for c in names}
            row["label_share"] = {c: m["per_class"][c]["support"] / n for c in names}
        rows.append(row)
    return rows


def prior_shift_decomposition(val_eval: dict[str, Any], test_eval: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Split the val -> test accuracy change into a class-mix part and a per-class-recall part.

    acc = sum_c pi_c * r_c, so  acc_test - acc_val = sum_c (pi_t - pi_v) r_v  +  sum_c pi_t (r_t - r_v).
    """
    pi_v = np.array([val_eval["per_class"][c]["support"] for c in names], dtype=float)
    pi_t = np.array([test_eval["per_class"][c]["support"] for c in names], dtype=float)
    pi_v, pi_t = pi_v / pi_v.sum(), pi_t / pi_t.sum()
    r_v = np.array([val_eval["per_class"][c]["recall"] for c in names])
    r_t = np.array([test_eval["per_class"][c]["recall"] for c in names])
    return {
        "val_accuracy": float(pi_v @ r_v),
        "test_accuracy": float(pi_t @ r_t),
        "total_change": float(pi_t @ r_t - pi_v @ r_v),
        "class_mix_effect": float((pi_t - pi_v) @ r_v),
        "per_class_recall_effect": float(pi_t @ (r_t - r_v)),
        "test_accuracy_at_val_class_mix": float(pi_v @ r_t),
        "val_class_shares": dict(zip(names, pi_v.tolist())),
        "test_class_shares": dict(zip(names, pi_t.tolist())),
    }


def _difference_ci(test_samples: np.ndarray, val_samples: np.ndarray, confidence: float) -> dict[str, float]:
    """Interval for (test - val) from independent bootstrap samples of the two splits."""
    d = test_samples - val_samples
    lo, hi = (1 - confidence) / 2, 1 - (1 - confidence) / 2
    return {"mean": float(d.mean()), "low": float(np.quantile(d, lo)), "high": float(np.quantile(d, hi))}


def _strip_samples(ci: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ci.items() if k != "_samples"}


# --- run ----------------------------------------------------------------------------
def run_final_evaluation(config: Config, *, allow_rerun: bool = False, figures: bool = True) -> dict[str, Any]:
    fe = config.raw["final_evaluation"]
    out_path = results_path(config)
    if out_path.exists() and not allow_rerun:
        raise FinalEvaluationError(
            f"{out_path.name} already exists: the holdout has been evaluated. Refusing to run again.")
    names = class_names(config)
    seed = config.seed

    if check_integrity(config).status != "pass":
        raise IntegrityError("Raw data does not match data/MANIFEST.json; refusing to evaluate.")
    raw_before = _test_raw_hashes(config)
    pipe, card = verify_selected_model(config)

    # Validation: reproduce Phase 4 exactly (proves the loaded model is the one that was selected).
    val = build.load_processed(config, "val")
    y_val = val["label"].to_numpy(dtype=np.int64)
    val_pred = np.asarray(pipe.predict(val["raw_text"].tolist()))
    val_eval = E.evaluate(y_val, val_pred, names)
    phase4 = read_json((config.root / config.raw["baselines"]["results_dir"]).resolve() / VALIDATION_RESULTS)
    recorded = phase4["models"][fe["model"]]["val"]
    if val_eval["confusion_matrix"] != recorded["confusion_matrix"]:
        raise FinalEvaluationError("Loaded model does not reproduce its Phase 4 validation results.")

    # The single use of the official test split.
    test = build.load_processed(config, "test")  # hash-verified against the processed manifest
    y_test = test["label"].to_numpy(dtype=np.int64)
    test_pred = np.asarray(pipe.predict(test["raw_text"].tolist()))
    test_eval = E.evaluate(y_test, test_pred, names)

    boot = fe["bootstrap"]
    test_ci = E.bootstrap_all_cis(y_test, test_pred, names, int(boot["resamples"]), seed, boot["confidence"])
    val_ci = E.bootstrap_all_cis(y_val, val_pred, names, int(boot["resamples"]), seed + 1, boot["confidence"])
    differences = {m: _difference_ci(test_ci["_samples"][m], val_ci["_samples"][m], boot["confidence"])
                   for m in PRIMARY}

    cleaned_test = [clean_text(t) for t in test["raw_text"]]
    cleaned_val = [clean_text(t) for t in val["raw_text"]]
    test_slices = slice_metrics(y_test, test_pred, slice_masks(pipe, cleaned_test, fe["slices"]), names)
    val_slices = slice_metrics(y_val, val_pred, slice_masks(pipe, cleaned_val, fe["slices"]), names)

    # The 3 conflicting-label test groups documented in Phase 3 (information only).
    summary = read_json(build.summary_path(config))
    conflict_ids = [i for g in summary.get("test_conflicting_label_groups", []) for i in g["ids"]]
    in_conflict = test["id"].isin(conflict_ids).to_numpy()

    pred_dir = (config.root / fe["predictions_dir"]).resolve()
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test["id"], "label": y_test, "pred": test_pred}).to_parquet(
        pred_dir / PREDICTIONS_FILENAME, index=False)
    res_dir = out_path.parent
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / TEST_REPORT_FILENAME).write_text(
        f"{LABEL}\nModel: {fe['model']} {card['params']}\n\n" + E.text_report(y_test, test_pred, names),
        encoding="utf-8")

    if _test_raw_hashes(config) != raw_before or check_integrity(config).status != "pass":
        raise IntegrityError("Raw test files changed during evaluation.")

    manifest = read_json(build.processed_dir(config) / build.MANIFEST_FILENAME)
    model_path, _ = model_paths(config, fe["model"])
    results: dict[str, Any] = {
        "label": LABEL,
        "evaluated_at": utc_now_iso(),
        "single_use": "This file's existence blocks re-running the final evaluation.",
        "model": {
            "name": fe["model"], "params": card["params"], "seed": card["seed"],
            "model_sha256": sha256_file(model_path), "model_card": card,
            "selection_basis": ("Predeclared validation selection rule and practical simplicity; statistically "
                                "tied with TF-IDF + LogReg on validation (not a significant advantage)."),
        },
        "evaluation_config": fe,
        "seed": seed,
        "data_fingerprints": {
            "processed_manifest_sha256": sha256_file(build.processed_dir(config) / build.MANIFEST_FILENAME),
            "test.parquet": manifest["outputs"]["test.parquet"],
            "val.parquet": manifest["outputs"]["val.parquet"],
            "raw_test_sha256": raw_before,
            "raw_files_verified_before_and_after": True,
            "cleaning_version": manifest["cleaning_pipeline"]["version"],
        },
        "class_names": names,
        "test": {**test_eval, "bootstrap_ci": _strip_samples(test_ci)},
        "validation_reproduced": {**val_eval, "bootstrap_ci": _strip_samples(val_ci),
                                  "matches_phase4": True},
        "test_minus_validation": differences,
        "class_distribution": {
            "train": phase4["train_label_counts"],
            "val": {c: val_eval["per_class"][c]["support"] for c in names},
            "test": {c: test_eval["per_class"][c]["support"] for c in names},
            "test_predicted": {c: test_eval["per_class"][c]["predicted"] for c in names},
        },
        "prior_shift_decomposition": prior_shift_decomposition(val_eval, test_eval, names),
        "slices": {"test": test_slices, "val": val_slices},
        "conflicting_label_test_rows": {
            "n_rows": int(in_conflict.sum()),
            "n_correct": int((test_pred[in_conflict] == y_test[in_conflict]).sum()),
        },
        "environment": environment_info(config.root),
    }
    write_json(results, out_path)

    if figures:
        from commentscope.analysis.final_test_figures import make_final_figures

        results["figures"] = make_final_figures(results, config.path("figures"))
        write_json(results, out_path)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-use final evaluation of the approved model on test.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    r = run_final_evaluation(load_config(args.config), figures=not args.no_figures)
    t = r["test"]
    print(f"{r['label']}\n  macro-F1 {t['macro_f1']:.4f}  macro-recall {t['macro_recall']:.4f}  "
          f"accuracy {t['accuracy']:.4f}  weighted-F1 {t['weighted_f1']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
