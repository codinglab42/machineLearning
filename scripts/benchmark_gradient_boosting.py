#!/usr/bin/env python3
"""Compare generic tree ensembles on reproducible synthetic data."""

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import ml_core


SEED = 42
SAMPLES = 600
PARAMETERS = [(20, 2), (20, 3), (50, 2), (50, 3)]


def make_data():
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(SAMPLES, 5))
    y_reg = np.sin(X[:, 0]) + 0.4 * X[:, 1] ** 2 + rng.normal(0, 0.15, SAMPLES)
    y_clf = (X[:, 0] + 0.8 * X[:, 1] + rng.normal(0, 0.4, SAMPLES) > 0).astype(float)
    indices = rng.permutation(SAMPLES)
    return X, y_reg, y_clf, (indices[:360], indices[360:480], indices[480:])


def regression_metrics(y, prediction):
    if prediction.shape != y.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid regression predictions")
    error = prediction - y
    squared_error = float(np.sum(error ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    if total == 0:
        raise ValueError("Benchmark regression target is constant")
    return {"r2": 1.0 - squared_error / total,
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error ** 2)))}


def classification_metrics(y, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError("Each classification split must contain both classes")
    if probabilities.shape != (len(y), 2) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid classification probabilities")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Classification probabilities outside [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Classification probabilities do not sum to one")
    p = probabilities[:, 1]
    clipped = np.clip(p, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
    log_loss = -float(np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))
    order = np.argsort(-p, kind="stable")
    sorted_y, sorted_p = y[order], p[order]
    last = np.r_[np.flatnonzero(sorted_p[:-1] != sorted_p[1:]), len(y) - 1]
    true_positives = np.cumsum(sorted_y)[last]
    recall = true_positives / true_positives[-1]
    precision = true_positives / (last + 1)
    average_precision = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return {"accuracy": float(np.mean((p > probabilities[:, 0]) == y)),
            "log_loss": log_loss, "average_precision": average_precision}


def timed_fit(model, X, y):
    start = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - start


def predict(model, X, classification):
    if classification:
        return np.asarray(model.predict_proba(X))
    return np.asarray(model.predict(X)).reshape(-1)


def metrics(y, prediction, classification):
    if classification:
        return classification_metrics(y, prediction)
    return regression_metrics(y, prediction)


def run_model(factory, X, y, splits, classification):
    train, validation, test = splits
    best = None
    for estimators, depth in PARAMETERS:
        model = factory(estimators, depth)
        timed_fit(model, X[train], y[train])
        validation_metrics = metrics(y[validation], predict(model, X[validation], classification),
                                     classification)
        criterion = validation_metrics["log_loss" if classification else "rmse"]
        if best is None or criterion < best[0]:
            best = (criterion, estimators, depth, validation_metrics)
    if best is None:
        raise RuntimeError("No benchmark configurations were evaluated")
    _, estimators, depth, validation_metrics = best
    model = factory(estimators, depth)
    final_train = np.concatenate((train, validation))
    train_seconds = timed_fit(model, X[final_train], y[final_train])
    start = time.perf_counter()
    prediction = predict(model, X[test], classification)
    inference_seconds = time.perf_counter() - start
    return {"parameters": {"n_estimators": estimators, "max_depth": depth},
            "validation": validation_metrics, "test": metrics(y[test], prediction, classification),
            "train_seconds": train_seconds, "inference_seconds": inference_seconds}


def run_baseline(y, splits, classification):
    train, validation, test = splits
    prior = float(np.mean(y[np.concatenate((train, validation))]))
    start = time.perf_counter()
    if classification:
        prediction = np.tile([1.0 - prior, prior], (len(test), 1))
    else:
        prediction = np.full(len(test), prior)
    inference_seconds = time.perf_counter() - start
    return {"test": metrics(y[test], prediction, classification),
            "train_seconds": None, "inference_seconds": inference_seconds}


def optional_factories(classification):
    factories = {}
    versions = {}
    if importlib.util.find_spec("sklearn") is None:
        versions["scikit-learn"] = None
    else:
        sklearn = importlib.import_module("sklearn")
        ensemble = importlib.import_module("sklearn.ensemble")
        versions["scikit-learn"] = sklearn.__version__
        cls = ensemble.GradientBoostingClassifier if classification else ensemble.GradientBoostingRegressor
        factories["scikit-learn GradientBoosting"] = (
            lambda n, depth, cls=cls: cls(n_estimators=n, max_depth=depth,
                                           learning_rate=0.1, random_state=SEED))
    if importlib.util.find_spec("xgboost") is None:
        versions["xgboost"] = None
    else:
        xgb = importlib.import_module("xgboost")
        versions["xgboost"] = xgb.__version__
        cls = xgb.XGBClassifier if classification else xgb.XGBRegressor
        factories["XGBoost"] = (
            lambda n, depth, cls=cls: cls(n_estimators=n, max_depth=depth, learning_rate=0.1,
                                           random_state=SEED, n_jobs=1, verbosity=0))
    return factories, versions


def build_type():
    cache = Path(ml_core.__file__).resolve().parent.parent / "CMakeCache.txt"
    if not cache.is_file():
        return None
    for line in cache.read_text(encoding="utf-8").splitlines():
        if line.startswith("CMAKE_BUILD_TYPE:STRING="):
            return line.split("=", 1)[1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new JSON report without overwriting")
    args = parser.parse_args()
    X, y_reg, y_clf, splits = make_data()
    report = {
        "protocol": {"seed": SEED, "samples": SAMPLES, "features": X.shape[1],
                     "split_sizes": [len(s) for s in splits],
                     "parameter_grid": [{"n_estimators": n, "max_depth": d}
                                        for n, d in PARAMETERS],
                     "selection": "minimum validation RMSE or log-loss; refit on train+validation",
                     "timing": "one fit and one batch prediction; no warmup or repeated runs",
                     "memory": "not measured",
                     "scope": "synthetic iid data; not a predictive-maintenance evaluation",
                     "external_implementations": "algorithms and unspecified defaults may differ"},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "ml_core_version": ml_core.__version__,
                        "ml_core_path": ml_core.__file__,
                        "ml_core_sha256": hashlib.sha256(Path(ml_core.__file__).read_bytes()).hexdigest(),
                        "cmake_build_type": build_type(),
                        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "git_revision": subprocess.run(
                            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                            check=True, capture_output=True, text=True).stdout.strip(),
                        "git_dirty": bool(subprocess.run(
                            ["git", "status", "--porcelain"], cwd=Path(__file__).resolve().parents[1],
                            check=True, capture_output=True, text=True).stdout.strip()),
                        "threads": {key: os.environ.get(key) for key in
                                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
        "results": {},
    }
    for task, y, classification in (("regression", y_reg, False), ("classification", y_clf, True)):
        if classification:
            factories = {
                "ml_core GradientBoosting": lambda n, d: ml_core.GradientBoostingClassifier(
                    n_estimators=n, max_depth=d, learning_rate=0.1),
                "ml_core RandomForest": lambda n, d: ml_core.RandomForestClassifier(
                    n_estimators=n, max_depth=d, random_state=SEED, n_jobs=1)}
        else:
            factories = {
                "ml_core GradientBoosting": lambda n, d: ml_core.GradientBoostingRegressor(
                    n_estimators=n, max_depth=d, learning_rate=0.1),
                "ml_core RandomForest": lambda n, d: ml_core.RandomForestRegressor(
                    n_estimators=n, max_depth=d, random_state=SEED, n_jobs=1)}
        external, versions = optional_factories(classification)
        factories.update(external)
        report["environment"]["optional_versions"] = versions
        results = {"constant baseline": run_baseline(y, splits, classification)}
        for name, factory in factories.items():
            results[name] = run_model(factory, X, y, splits, classification)
            if name == "ml_core RandomForest":
                results[name]["fixed_parameters"] = {
                    "random_state": SEED, "n_jobs": 1, "bootstrap": True,
                    "max_features": "auto", "sample_ratio": 1.0,
                    "min_samples_split": 2, "min_samples_leaf": 1}
            else:
                results[name]["fixed_parameters"] = {"learning_rate": 0.1,
                                                      "random_state": SEED}
                if name == "ml_core GradientBoosting":
                    results[name]["fixed_parameters"] = {
                        "learning_rate": 0.1, "min_samples_split": 2,
                        "min_samples_leaf": 1}
                if name == "XGBoost":
                    results[name]["fixed_parameters"]["n_jobs"] = 1
        report["results"][task] = results
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
