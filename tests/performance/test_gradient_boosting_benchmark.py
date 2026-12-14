import importlib.util
from pathlib import Path

import numpy as np
import pytest


script = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_gradient_boosting.py"
spec = importlib.util.spec_from_file_location("benchmark_gradient_boosting", script)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_model_selection_never_trains_or_selects_on_test_data():
    fits, predictions = [], []

    class Model:
        def fit(self, X, y):
            fits.append(set(X[:, 0]))

        def predict(self, X):
            predictions.append(set(X[:, 0]))
            return X[:, 0]

    X = np.arange(10.0).reshape(-1, 1)
    splits = (np.arange(6), np.arange(6, 8), np.arange(8, 10))
    result = benchmark.run_model(lambda n, depth: Model(), X, X[:, 0], splits, False)
    assert fits[:-1] == [set(range(6))] * len(benchmark.PARAMETERS)
    assert fits[-1] == set(range(8))
    assert predictions[:-1] == [set(range(6, 8))] * len(benchmark.PARAMETERS)
    assert predictions[-1] == {8, 9}
    assert result["test"]["rmse"] == 0


def test_classification_metrics_handle_ties_and_reject_bad_outputs():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.8, 0.8, 0.8, 0.1])
    assert benchmark.classification_metrics(y, np.column_stack((1 - p, p)))[
        "average_precision"
    ] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        benchmark.classification_metrics(y, np.ones((4, 2)))
    saturated = np.array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert np.isfinite(benchmark.classification_metrics(y, saturated)["log_loss"])


def test_optional_factories_do_not_share_implementation():
    factories, _ = benchmark.optional_factories(False)
    if "scikit-learn GradientBoosting" in factories and "XGBoost" in factories:
        assert factories["scikit-learn GradientBoosting"](20, 2).__class__.__module__.startswith(
            "sklearn."
        )
        assert factories["XGBoost"](20, 2).__class__.__module__.startswith("xgboost.")
