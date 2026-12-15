#!/usr/bin/env python3
"""Exercise validation-based boosting on reproducible synthetic data."""

import json
import platform
import resource
import time

import numpy as np

import ml_core


def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(600, 4))
    regression = np.sin(X[:, 0]) + 0.4 * X[:, 1] + rng.normal(0, 0.1, len(X))
    classification = np.argmax(
        np.column_stack((X[:, 0], X[:, 1], -X[:, 0] - X[:, 1])), axis=1
    ).astype(float)
    train, validation, test = np.split(rng.permutation(len(X)), [360, 480])
    results = {}
    for name, cls, y in (
        ("regression", ml_core.GradientBoostingRegressor, regression),
        ("multiclass", ml_core.GradientBoostingClassifier, classification),
    ):
        model = cls(n_estimators=50, max_depth=3, n_iter_no_change=5, tol=1e-4)
        start = time.perf_counter()
        model.fit(X[train], y[train], X_val=X[validation], y_val=y[validation])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        prediction = model.predict(X[test])
        predict_seconds = time.perf_counter() - start
        if name == "regression":
            metric = {"rmse": float(np.sqrt(np.mean((prediction - y[test]) ** 2)))}
        else:
            probabilities = model.predict_proba(X[test])
            if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
                raise ValueError("Invalid classification probabilities")
            metric = {"accuracy": float(np.mean(prediction == y[test]))}
        results[name] = {
            "retained_stages": model.n_estimators_,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "test": metric,
        }
    print(json.dumps({
        "seed": 42,
        "samples": len(X),
        "split_sizes": [len(train), len(validation), len(test)],
        "parameters": {"n_estimators": 50, "max_depth": 3, "n_iter_no_change": 5, "tol": 1e-4},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "module": ml_core.__file__, "module_version": ml_core.__version__},
        "peak_process_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_process_rss_units": "KiB on Linux; includes interpreter, data and both models",
        "scope": "single synthetic run; not an industrial validation",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
