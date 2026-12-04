"""Train, tune and compare the Phase 4 baselines on processed train/val.

Protocol (fixed in ``configs/default.yaml`` -> ``baselines`` before any run):

1. Load processed **train** and **val** (hash-verified against the Phase 3 manifest).
   The official test split is never loaded here: ``load_split_for_phase4`` refuses it.
2. For each model, evaluate every grid setting: fit on train, score on val.
   TF-IDF features are fitted on train once per n-gram setting and reused across C values,
   which is equivalent to refitting the pipeline (the cached TF-IDF is fitted on train only).
3. Pick each model's best setting by val macro-F1, then macro-recall, then accuracy, then
   grid order (simpler / more regularised first).
4. Refit the chosen setting as one end-to-end Pipeline on train only. Its val predictions
   must equal the tuning run's predictions, or the run stops.
5. Compare the four tuned models on val (same rule), with bootstrap intervals and paired
   bootstrap differences. Save models (git-ignored) and metrics (committed, no text).

Usage::

    python -m commentscope.models.train [--config PATH] [--no-figures]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from commentscope.config import Config, load_config
from commentscope.features.text import TextCleaner, make_tfidf
from commentscope.models import baselines as B
from commentscope.models import evaluation as E
from commentscope.models.vader import VaderClassifier, labels_from_compound
from commentscope.preprocessing import build
from commentscope.preprocessing.clean import CLEANING_VERSION
from commentscope.utils.io import read_json, write_json
from commentscope.utils.provenance import environment_info, sha256_file, utc_now_iso
from commentscope.utils.seed import set_seed

ALLOWED_SPLITS = ("train", "val")
RESULTS_FILENAME = "validation_results.json"
GRID_FILENAME = "grid_search.csv"
COMPARISON_FILENAME = "model_comparison.csv"
VAL_PREDICTIONS_FILENAME = "val_predictions.parquet"


class TestSplitAccessError(RuntimeError):
    """Raised if Phase 4 code asks for any split other than train or val."""


def load_split_for_phase4(config: Config, split: str) -> pd.DataFrame:
    if split not in ALLOWED_SPLITS:
        raise TestSplitAccessError(f"Phase 4 may only read {ALLOWED_SPLITS}; refused {split!r}.")
    return build.load_processed(config, split)


def class_names(config: Config) -> list[str]:
    mapping = config.label_mapping
    names = [mapping[i] for i in sorted(mapping)]
    if names != ["negative", "neutral", "positive"]:
        raise ValueError(f"Baselines assume label ids 0/1/2 = negative/neutral/positive, got {mapping}")
    return names


def selection_key(metrics: dict[str, Any], selection: dict[str, Any]) -> tuple[float, ...]:
    return tuple(metrics[m] for m in [selection["metric"], *selection["tie_breakers"]])


def _jsonable_params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}


def _fit_predict(clf, X_fit, y_fit, X_pred) -> tuple[np.ndarray, float, int]:
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_fit, y_fit)
    seconds = time.perf_counter() - start
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return np.asarray(clf.predict(X_pred)), seconds, n_conv


def tune_model(name: str, X_tr: list[str], y_tr: np.ndarray, X_va: list[str], y_va: np.ndarray,
               bcfg: dict[str, Any], seed: int, names: list[str]) -> list[dict[str, Any]]:
    """Evaluate every grid setting of one model on val. Returns trials with val predictions."""
    grid = B.param_grid(name, bcfg)
    trials: list[dict[str, Any]] = []

    def record(params, pred, seconds, n_conv):
        trials.append({"model": name, "params": params, "val": E.evaluate(y_va, pred, names),
                       "val_pred": pred, "fit_seconds": seconds, "convergence_warnings": n_conv})

    if name == "majority":
        pipe = B.make_pipeline(name, grid[0], bcfg, seed)
        pred, sec, nc = _fit_predict(pipe, X_tr, y_tr, X_va)
        record(grid[0], pred, sec, nc)
    elif name == "vader":
        cleaned_va = TextCleaner().fit(X_tr).transform(X_va)
        compound = VaderClassifier().compound(cleaned_va)
        for params in grid:
            record(params, labels_from_compound(compound, params["neutral_threshold"]), 0.0, 0)
    else:
        cleaner = TextCleaner().fit(X_tr, y_tr)
        cleaned_tr, cleaned_va = cleaner.transform(X_tr), cleaner.transform(X_va)
        by_ngram: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for params in grid:
            by_ngram.setdefault(params["ngram_range"], []).append(params)
        for ngram, group in by_ngram.items():
            vec = make_tfidf(bcfg["tfidf"], ngram)
            F_tr = vec.fit_transform(cleaned_tr)  # vocabulary + IDF from train only
            F_va = vec.transform(cleaned_va)
            for params in group:
                clf = B.make_classifier(name, params, bcfg, seed)
                pred, sec, nc = _fit_predict(clf, F_tr, y_tr, F_va)
                record(params, pred, sec, nc)
    # Trials are in grid order (grouping by n-gram preserves it); the index is the last tie-break.
    for i, t in enumerate(trials):
        t["grid_index"] = i
    return trials


def best_trial(trials: list[dict[str, Any]], selection: dict[str, Any]) -> dict[str, Any]:
    # max() keeps the first maximum, so equal keys resolve to the earlier (simpler) grid entry.
    return max(trials, key=lambda t: selection_key(t["val"], selection))


def fit_final(name: str, params: dict[str, Any], X_tr: list[str], y_tr: np.ndarray, bcfg, seed: int):
    pipe = B.make_pipeline(name, params, bcfg, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipe.fit(X_tr, y_tr)
    return pipe


def data_fingerprints(config: Config) -> dict[str, Any]:
    manifest_path = build.processed_dir(config) / build.MANIFEST_FILENAME
    manifest = read_json(manifest_path)
    return {
        "processed_manifest_sha256": sha256_file(manifest_path),
        "cleaning_version": manifest["cleaning_pipeline"]["version"],
        "processed_files_used": {f"{s}.parquet": manifest["outputs"][f"{s}.parquet"] for s in ALLOWED_SPLITS},
        "raw_inputs_sha256": manifest["raw_inputs_sha256"],
        "source_commit": manifest["source_commit"],
    }


def _model_card(name, params, pipe, seed, fingerprints, n_train, model_path) -> dict[str, Any]:
    card: dict[str, Any] = {
        "model": name,
        "display_name": B.DISPLAY_NAMES[name],
        "params": _jsonable_params(params),
        "pipeline": [f"{step}: {type(est).__name__}" for step, est in pipe.steps],
        "seed": seed,
        "trained_on": "processed train split only",
        "n_train": n_train,
        "cleaning_version": CLEANING_VERSION,
        "data_fingerprints": fingerprints,
        "model_file": model_path.name,
        "model_sha256": sha256_file(model_path),
        "trained_at": utc_now_iso(),
    }
    if "tfidf" in pipe.named_steps:
        card["tfidf_vocabulary_size"] = len(pipe.named_steps["tfidf"].vocabulary_)
    return card


def run(config: Config, *, figures: bool = True) -> dict[str, Any]:
    bcfg = config.raw["baselines"]
    seed = config.seed
    set_seed(seed)
    names = class_names(config)
    fingerprints = data_fingerprints(config)

    train = load_split_for_phase4(config, "train")
    val = load_split_for_phase4(config, "val")
    X_tr, y_tr = train["raw_text"].tolist(), train["label"].to_numpy(dtype=np.int64)
    X_va, y_va = val["raw_text"].tolist(), val["label"].to_numpy(dtype=np.int64)

    out_dir = (config.root / bcfg["output_dir"]).resolve()
    res_dir = (config.root / bcfg["results_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    selection = bcfg["selection"]
    boot = bcfg["bootstrap"]
    idx = E.bootstrap_indices(len(y_va), int(boot["resamples"]), seed)

    grid_rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    val_preds: dict[str, np.ndarray] = {}
    for name in B.MODEL_NAMES:
        trials = tune_model(name, X_tr, y_tr, X_va, y_va, bcfg, seed, names)
        best = best_trial(trials, selection)
        pipe = fit_final(name, best["params"], X_tr, y_tr, bcfg, seed)
        final_val_pred = np.asarray(pipe.predict(X_va))
        if not np.array_equal(final_val_pred, best["val_pred"]):
            raise AssertionError(f"{name}: refitted pipeline disagrees with the tuning run on val.")
        train_pred = np.asarray(pipe.predict(X_tr))

        model_path = out_dir / f"{name}.joblib"
        joblib.dump(pipe, model_path)
        card = _model_card(name, best["params"], pipe, seed, fingerprints, len(X_tr), model_path)
        write_json(card, out_dir / f"{name}.json")

        for t in trials:
            grid_rows.append({
                "model": name, "grid_index": t["grid_index"], **{f"param_{k}": (str(v) if isinstance(v, tuple) else v)
                                                                for k, v in t["params"].items()},
                "val_macro_f1": t["val"]["macro_f1"], "val_macro_recall": t["val"]["macro_recall"],
                "val_accuracy": t["val"]["accuracy"], "val_weighted_f1": t["val"]["weighted_f1"],
                "fit_seconds": round(t["fit_seconds"], 3), "convergence_warnings": t["convergence_warnings"],
                "selected": t is best,
            })
        val_preds[name] = final_val_pred
        models[name] = {
            "display_name": B.DISPLAY_NAMES[name],
            "selected_params": _jsonable_params(best["params"]),
            "grid_size": len(trials),
            "selected_grid_index": best["grid_index"],
            "convergence_warnings_in_grid": int(sum(t["convergence_warnings"] for t in trials)),
            "train": E.evaluate(y_tr, train_pred, names),
            "val": E.evaluate(y_va, final_val_pred, names),
            "val_bootstrap_ci": E.bootstrap_ci(y_va, final_val_pred, len(names), idx, boot["confidence"]),
            "model_card": card,
        }
        (res_dir / f"classification_report_{name}_train.txt").write_text(
            E.text_report(y_tr, train_pred, names), encoding="utf-8")
        (res_dir / f"classification_report_{name}_val.txt").write_text(
            E.text_report(y_va, final_val_pred, names), encoding="utf-8")
        print(f"[{name}] val macro-F1={models[name]['val']['macro_f1']:.4f} "
              f"macro-recall={models[name]['val']['macro_recall']:.4f} params={best['params']}")

    ranking = sorted(B.MODEL_NAMES, key=lambda m: selection_key(models[m]["val"], selection), reverse=True)
    chosen = ranking[0]
    comparisons = {
        other: E.paired_bootstrap(y_va, val_preds[chosen], val_preds[other], len(names), idx, boot["confidence"])
        for other in ranking[1:]
    }

    pd.DataFrame(grid_rows).to_csv(res_dir / GRID_FILENAME, index=False, float_format="%.6f", lineterminator="\n")
    comparison = pd.DataFrame([
        {"model": m, "display_name": models[m]["display_name"], "rank": ranking.index(m) + 1,
         **{f"val_{k}": models[m]["val"][k] for k in ("macro_f1", "macro_recall", "accuracy", "weighted_f1")},
         **{f"val_recall_{c}": models[m]["val"]["per_class"][c]["recall"] for c in names},
         **{f"val_f1_{c}": models[m]["val"]["per_class"][c]["f1"] for c in names},
         **{f"train_{k}": models[m]["train"][k] for k in ("macro_f1", "macro_recall", "accuracy")}}
        for m in B.MODEL_NAMES
    ])
    comparison.to_csv(res_dir / COMPARISON_FILENAME, index=False, float_format="%.6f", lineterminator="\n")
    pd.DataFrame({"id": val["id"], "label": y_va, **{f"pred_{m}": p for m, p in val_preds.items()}}).to_parquet(
        out_dir / VAL_PREDICTIONS_FILENAME, index=False)  # git-ignored with the models

    results = {
        "phase": 4,
        "generated_at": utc_now_iso(),
        "protocol": {
            "fit_on": "processed train", "selected_on": "processed val",
            "test_split_read": False,
            "selection": selection, "bootstrap": boot,
            "class_weight_source": "class_weight='balanced' uses training-split class counts only",
        },
        "seed": seed,
        "class_names": names,
        "data_fingerprints": fingerprints,
        "config_baselines": bcfg,
        "split_sizes": {"train": len(X_tr), "val": len(X_va)},
        "val_label_counts": {n: int((y_va == i).sum()) for i, n in enumerate(names)},
        "train_label_counts": {n: int((y_tr == i).sum()) for i, n in enumerate(names)},
        "models": models,
        "ranking": ranking,
        "selected_model": chosen,
        "selected_vs_others_paired_bootstrap": comparisons,
        "environment": environment_info(config.root),
    }
    write_json(results, res_dir / RESULTS_FILENAME)

    if figures:
        from commentscope.analysis.baseline_figures import make_figures

        trials_df = pd.read_csv(res_dir / GRID_FILENAME)
        results["figures"] = make_figures(results, trials_df, config.path("figures"))
        write_json(results, res_dir / RESULTS_FILENAME)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare the Phase 4 baselines (train/val only).")
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    results = run(load_config(args.config), figures=not args.no_figures)
    print(f"\nSelected on validation: {results['selected_model']}  (ranking: {', '.join(results['ranking'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
