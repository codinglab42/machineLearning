"""Reproducible synthetic failure-classification benchmark."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import ml_core as ml


ROOT = Path(__file__).resolve().parents[1]
ASSETS = 12
CYCLES = 5
CYCLE_LENGTH = 64
WINDOW = 5
HORIZON = 4
MODELS = {
    "constant": {},
    "decision_tree": {"max_depth": 4, "min_samples_leaf": 4},
    "random_forest": {
        "n_estimators": 24,
        "max_depth": 6,
        "min_samples_leaf": 4,
        "n_jobs": 1,
    },
}


def generate_samples(seed):
    """Generate independent run-to-failure cycles with asset-specific offsets."""
    rng = np.random.default_rng(seed)
    samples = []
    for asset in range(ASSETS):
        offset = rng.normal(0.0, 0.25)
        for cycle in range(CYCLES):
            scale = rng.uniform(0.8, 1.2)
            progress = np.arange(CYCLE_LENGTH) / (CYCLE_LENGTH - 1)
            signal = offset + scale * np.maximum(progress - 0.65, 0) ** 2 * 4
            signal += rng.normal(0.0, 0.13, CYCLE_LENGTH)
            start = cycle * CYCLE_LENGTH
            failure = start + CYCLE_LENGTH - 1
            for step in range(WINDOW - 1, CYCLE_LENGTH - 1):
                timestamp = start + step
                window = signal[step - WINDOW + 1 : step + 1]
                samples.append(
                    {
                        "asset": asset,
                        "cycle": cycle,
                        "window_start": timestamp - WINDOW + 1,
                        "prediction_time": timestamp,
                        "target_end": min(timestamp + HORIZON, failure),
                        "failure_time": failure,
                        "label_available": min(timestamp + HORIZON, failure),
                        "label": int(failure <= timestamp + HORIZON),
                        "mean": float(np.mean(window)),
                        "slope": float(window[-1] - window[0]),
                    }
                )
    return samples


def assign_splits(samples, scenario, seed):
    if scenario == "observed_assets":
        return ["train" if row["cycle"] < 3 else
                "validation" if row["cycle"] == 3 else "test" for row in samples]
    if scenario == "unseen_assets":
        assets = np.random.default_rng(seed).permutation(ASSETS)
        groups = {
            int(asset): split
            for split, group in (("train", assets[:8]),
                                 ("validation", assets[8:10]),
                                 ("test", assets[10:]))
            for asset in group
        }
        return [
            groups[row["asset"]]
            if (groups[row["asset"]] == "train" and row["cycle"] < 3)
            or (groups[row["asset"]] == "validation" and row["cycle"] == 3)
            or (groups[row["asset"]] == "test" and row["cycle"] == 4)
            else "excluded"
            for row in samples
        ]
    raise ValueError(f"Unknown scenario: {scenario}")


def classification_metrics(labels, scores, threshold):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.size == 0 or labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be nonempty matching vectors")
    if (not np.all(np.isin(labels, [0, 1])) or not np.all(np.isfinite(scores))
            or not np.isfinite(threshold)):
        raise ValueError("Labels must be binary; scores and threshold must be finite")
    predictions = scores >= threshold
    tp = int(np.sum(predictions & (labels == 1)))
    fp = int(np.sum(predictions & (labels == 0)))
    fn = int(np.sum(~predictions & (labels == 1)))
    tn = int(np.sum(~predictions & (labels == 0)))
    positives = tp + fn
    negatives = tn + fp
    undefined = {}

    def ratio(name, numerator, denominator):
        if denominator == 0:
            undefined[name] = "zero denominator"
            return None
        return numerator / denominator

    precision = ratio("precision", tp, tp + fp)
    recall = ratio("recall", tp, positives)
    f1 = ratio("f1", 2 * tp, 2 * tp + fp + fn)
    curve = []
    average_precision = None
    if not positives or not negatives:
        undefined["average_precision"] = "both classes are required"
    else:
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        sorted_labels = labels[order]
        cumulative_positive = np.cumsum(sorted_labels)
        group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
        previous_recall = 0.0
        average_precision = 0.0
        for end in group_ends:
            point_recall = float(cumulative_positive[end] / positives)
            point_precision = float(cumulative_positive[end] / (end + 1))
            average_precision += (point_recall - previous_recall) * point_precision
            curve.append(
                {
                    "threshold": float(sorted_scores[end]),
                    "precision": point_precision,
                    "recall": point_recall,
                }
            )
            previous_recall = point_recall
    return {
        "samples": int(labels.size),
        "positive": positives,
        "negative": negatives,
        "prevalence": positives / labels.size,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": average_precision,
        "pr_curve": curve,
        "undefined": undefined,
    }


def select_threshold(labels, scores):
    """Maximize validation F1; prefer the highest threshold when tied."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Validation must contain both classes to select a threshold")
    candidates = np.unique(scores)[::-1]
    best_threshold = None
    best_f1 = -1.0
    for threshold in candidates:
        f1 = classification_metrics(labels, scores, threshold)["f1"]
        if f1 is None:
            raise ValueError("Validation F1 is undefined")
        if f1 > best_f1:
            best_threshold = float(threshold)
            best_f1 = f1
    if best_threshold is None:
        raise ValueError("Validation scores are empty")
    return best_threshold


def model_scores(name, X_train, y_train, X_eval, seed):
    if name == "constant":
        start = time.perf_counter()
        probability = float(np.mean(y_train))
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        scores = np.full(len(X_eval), probability)
    else:
        options = dict(MODELS[name], random_state=seed)
        model = (ml.DecisionTreeClassifier(**options) if name == "decision_tree"
                 else ml.RandomForestClassifier(**options))
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        positive = np.flatnonzero(np.asarray(model.classes_) == 1)
        if len(positive) != 1:
            raise ValueError(f"{name}: training must contain the positive class")
        start = time.perf_counter()
        scores = model.predict_proba(X_eval)[:, positive[0]]
    inference_seconds = time.perf_counter() - start
    return scores, fit_seconds, inference_seconds


def git_output(*args):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def build_metadata(binding):
    cache = binding.parent.parent / "CMakeCache.txt"
    if not cache.is_file():
        return {"status": "CMake cache not found beside binding build", "options": None}
    names = {
        "CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS",
        "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CXX_FLAGS_DEBUG",
        "BUILD_SHARED_LIBS", "BUILD_PYTHON_BINDINGS", "USE_OPENMP", "USE_PCH",
    }
    options = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if "=" not in line or ":" not in line:
            continue
        key, value = line.split("=", 1)
        name = key.split(":", 1)[0]
        if name in names:
            options[name] = value
    return {
        "status": "current CMake cache; may not match the compiled binary",
        "cache_path": str(cache),
        "options": options,
    }


def run_benchmark(output_dir, seed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    samples = generate_samples(seed)
    fields = list(samples[0])
    X = np.array([[row["mean"], row["slope"]] for row in samples])
    y = np.array([row["label"] for row in samples], dtype=float)
    binding = Path(ml.__file__).resolve()
    report = {
        "scope": "synthetic failure classification; not industrial validation",
        "seed": seed,
        "generator": {
            "assets": ASSETS, "cycles_per_asset": CYCLES,
            "cycle_length": CYCLE_LENGTH, "window": WINDOW, "horizon": HORIZON,
            "generator_source": "scripts/benchmark_predictive_maintenance.py",
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "samples_sha256": hashlib.sha256(
                json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "failure": "last step of each independent cycle",
            "target": "failure in (prediction_time, prediction_time + horizon]",
            "label_availability": "horizon end or observed failure, whichever is earlier",
            "excluded_windows": "first four steps lack history; failure step is not a prediction",
        },
        "split_rules": {
            "observed_assets": "all assets: cycles 0-2 train, 3 validation, 4 test",
            "unseen_assets": "seeded 8/2/2 asset groups; cycles 0-2 train, 3 validation, 4 test; other cycles excluded",
            "intervals": "inclusive feature bounds, target interval (prediction_time, target_end]",
            "purge": "windows and targets are restricted to a cycle; failure events do not cross splits",
            "cutoffs": {"train_before": 192, "validation_before": 256},
        },
        "features": ["mean", "slope"],
        "preprocessing": "none; features use only the current five-step window",
        "selection": "maximum validation F1; highest score threshold on ties",
        "models": MODELS,
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"),
            "git_status": git_output("status", "--short"),
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "binding_path": str(binding),
            "binding_sha256": hashlib.sha256(binding.read_bytes()).hexdigest(),
            "build": build_metadata(binding),
        },
        "scenarios": {},
    }
    for scenario in ("observed_assets", "unseen_assets"):
        splits = assign_splits(samples, scenario, seed)
        split_array = np.array(splits)
        train = split_array == "train"
        evaluation = (split_array == "validation") | (split_array == "test")
        eval_indices = np.flatnonzero(evaluation)
        eval_assets = np.array([samples[i]["asset"] for i in eval_indices])
        scenario_report = {
            "asset_ids": {
                split: sorted({row["asset"] for row, assigned in zip(samples, splits)
                               if assigned == split})
                for split in ("train", "validation", "test")
            },
            "excluded_samples": int(np.sum(split_array == "excluded")),
            "training_samples": int(np.sum(train)),
            "training_positives": int(np.sum(y[train])),
            "models": {},
        }
        prediction_rows = {int(i): {} for i in eval_indices}
        for name in MODELS:
            scores, fit_seconds, inference_seconds = model_scores(
                name, X[train], y[train], X[evaluation], seed
            )
            eval_splits = split_array[evaluation]
            eval_y = y[evaluation]
            validation = eval_splits == "validation"
            threshold = select_threshold(eval_y[validation], scores[validation])
            results = {}
            for split in ("validation", "test"):
                mask = eval_splits == split
                results[split] = classification_metrics(eval_y[mask], scores[mask], threshold)
                results[split]["per_asset"] = {
                    str(asset): classification_metrics(
                        eval_y[mask & (eval_assets == asset)],
                        scores[mask & (eval_assets == asset)],
                        threshold,
                    )
                    for asset in scenario_report["asset_ids"][split]
                }
            for index, score in zip(eval_indices, scores):
                prediction_rows[int(index)][f"{name}_score"] = float(score)
                prediction_rows[int(index)][f"{name}_prediction"] = int(score >= threshold)
            scenario_report["models"][name] = {
                "threshold": threshold,
                "fit_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
                "inference_batch_size": int(np.sum(evaluation)),
                "timing_scope": (
                    "single fit and one batched score computation; "
                    "no warm-up or repetitions"
                ),
                "results": results,
            }
        with (output_dir / f"{scenario}.csv").open("x", newline="", encoding="utf-8") as file:
            score_fields = [item for name in MODELS for item in
                            (f"{name}_score", f"{name}_prediction")]
            writer = csv.DictWriter(file, fieldnames=fields + ["split"] + score_fields)
            writer.writeheader()
            for index, (row, split) in enumerate(zip(samples, splits)):
                writer.writerow({**row, "split": split, **prediction_rows.get(index, {})})
        report["scenarios"][scenario] = scenario_report
    with (output_dir / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for CSV predictions and JSON report")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(args.output_dir, args.seed)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
