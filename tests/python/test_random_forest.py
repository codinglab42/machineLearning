import tempfile
import unittest
from pathlib import Path

import numpy as np

import ml_core as ml


class TestRandomForestClassifier(unittest.TestCase):
    def test_seeded_fit_probabilities_and_serialization(self) -> None:
        X = np.arange(30.0).reshape(-1, 1)
        y = np.where(X[:, 0] < 15, -2.0, 5.0)
        model = ml.RandomForestClassifier(
            n_estimators=13,
            max_depth=5,
            max_features=1,
            random_state=27,
        )
        model.fit(X, y, sample_weight=np.ones(y.size))
        probabilities = model.predict_proba(X)

        self.assertEqual(model.n_estimators, 13)
        self.assertTrue(model.is_fitted)
        np.testing.assert_array_equal(model.classes_, [-2.0, 5.0])
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        np.testing.assert_array_equal(model.predict(X), y)
        self.assertGreater(model.feature_importances_.sum(), 0.99)

        same_seed = ml.RandomForestClassifier(
            n_estimators=13,
            max_depth=5,
            max_features=1,
            random_state=27,
        )
        same_seed.fit(X, y)
        np.testing.assert_array_equal(same_seed.predict_proba(X), probabilities)

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "forest.bin")
            model.save(path)
            restored = ml.RandomForestClassifier()
            restored.load(path)
        np.testing.assert_array_equal(restored.predict_proba(X), probabilities)
        self.assertEqual(restored.n_estimators, 13)

    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            ml.RandomForestClassifier(n_estimators=0)
        with self.assertRaises(ValueError):
            ml.RandomForestClassifier(sample_ratio=0)

    def test_probabilities_include_classes_absent_from_bootstrap_trees(self) -> None:
        X = np.arange(4.0).reshape(-1, 1)
        y = np.array([0.0, 0.0, 1.0, 1.0])
        model = ml.RandomForestClassifier(
            n_estimators=9,
            max_depth=1,
            sample_ratio=0.25,
            random_state=31,
        )
        model.fit(X, y)

        probabilities = model.predict_proba(X)
        self.assertEqual(probabilities.shape, (4, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_sample_weights_are_forwarded_to_trees_without_bootstrap(self) -> None:
        X = np.ones((4, 1))
        y = np.array([0.0, 0.0, 0.0, 1.0])
        model = ml.RandomForestClassifier(n_estimators=1, bootstrap=False)
        model.fit(X, y, sample_weight=np.array([1.0, 1.0, 1.0, 3.0]))

        np.testing.assert_allclose(model.predict_proba(X)[0], [0.5, 0.5])

    def test_oob_estimates_and_parallel_training_are_reproducible(self) -> None:
        X = np.arange(48.0).reshape(24, 2)
        y = np.where(X[:, 0] < 24, 0.0, 1.0)
        sequential = ml.RandomForestClassifier(
            n_estimators=32, max_features=1, random_state=17, oob_score=True
        )
        parallel = ml.RandomForestClassifier(
            n_estimators=32,
            max_features=1,
            random_state=17,
            n_jobs=3,
            oob_score=True,
        )
        sequential.fit(X, y)
        parallel.fit(X, y)

        np.testing.assert_array_equal(
            parallel.predict_proba(X), sequential.predict_proba(X)
        )
        np.testing.assert_array_equal(
            parallel.oob_decision_function_, sequential.oob_decision_function_
        )
        self.assertEqual(parallel.oob_prediction_.shape, y.shape)
        self.assertTrue(np.all(np.isfinite(parallel.oob_prediction_)))
        self.assertEqual(parallel.n_jobs, 3)
        self.assertTrue(np.isfinite(parallel.oob_score_))

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "forest.bin")
            parallel.save(path)
            restored = ml.RandomForestClassifier()
            restored.load(path)
        self.assertEqual(restored.n_jobs, 3)
        np.testing.assert_array_equal(
            restored.oob_decision_function_, parallel.oob_decision_function_
        )
        self.assertEqual(restored.oob_score_, parallel.oob_score_)

    def test_oob_requires_bootstrap_and_is_opt_in(self) -> None:
        with self.assertRaises(ValueError):
            ml.RandomForestClassifier(bootstrap=False, oob_score=True)

        model = ml.RandomForestClassifier(n_estimators=2)
        model.fit(np.arange(4.0).reshape(-1, 1), np.array([0.0, 0.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            _ = model.oob_score_

    def test_oob_uncovered_rows_are_nan(self) -> None:
        model = ml.RandomForestClassifier(n_estimators=1, oob_score=True)
        X = np.array([[1.0]])
        model.fit(X, np.array([4.0]))

        self.assertTrue(np.isnan(model.oob_score_))
        self.assertTrue(np.isnan(model.oob_prediction_[0]))
        self.assertTrue(np.all(np.isnan(model.oob_decision_function_[0])))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "forest.bin")
            model.save(path)
            restored = ml.RandomForestClassifier()
            restored.load(path)
        self.assertTrue(np.isnan(restored.oob_score_))
        self.assertTrue(np.isnan(restored.oob_prediction_[0]))

    def test_oob_partial_coverage_with_single_tree(self) -> None:
        X = np.arange(128.0).reshape(64, 2)
        y = np.where(X[:, 0] < 64, 0.0, 1.0)
        model = ml.RandomForestClassifier(
            n_estimators=1,
            sample_ratio=0.25,
            random_state=53,
            oob_score=True,
        )
        model.fit(X, y)

        probabilities = model.oob_decision_function_
        covered = np.isfinite(model.oob_prediction_)
        self.assertGreater(np.count_nonzero(covered), 0)
        self.assertLess(np.count_nonzero(covered), y.size)
        self.assertTrue(np.all(np.isfinite(probabilities[covered])))
        self.assertTrue(np.all(np.isnan(probabilities[~covered])))

    def test_rare_positive_sample_weights_with_small_bootstrap_ratio(self) -> None:
        rows = 256
        X = np.arange(rows, dtype=float).reshape(-1, 1)
        y = np.where(X[:, 0] == rows - 1, 1.0, 0.0)
        sample_weight = np.zeros(rows)
        sample_weight[-1] = 1.0
        model = ml.RandomForestClassifier(
            n_estimators=5,
            sample_ratio=1.0 / rows,
            random_state=61,
        )
        model.fit(X, y, sample_weight=sample_weight)

        np.testing.assert_array_equal(model.predict(X), np.ones(rows))


class TestRandomForestRegressor(unittest.TestCase):
    def test_fit_predict_score_and_serialization(self) -> None:
        X = np.arange(20.0).reshape(-1, 1)
        y = X[:, 0] ** 2
        model = ml.RandomForestRegressor(
            n_estimators=15,
            max_depth=8,
            random_state=19,
        )
        model.fit(X, y)

        predictions = model.predict(X)
        self.assertEqual(predictions.shape, y.shape)
        self.assertGreater(model.score(X, y), 0.8)
        np.testing.assert_allclose(model.feature_importances_, [1.0])

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "forest.bin")
            model.save(path)
            restored = ml.RandomForestRegressor()
            restored.load(path)
        np.testing.assert_array_equal(restored.predict(X), predictions)
        self.assertEqual(restored.n_estimators, 15)

    def test_sample_weights_are_forwarded_to_trees_without_bootstrap(self) -> None:
        X = np.ones((4, 1))
        y = np.array([0.0, 0.0, 0.0, 8.0])
        model = ml.RandomForestRegressor(n_estimators=1, bootstrap=False)
        model.fit(X, y, sample_weight=np.array([1.0, 1.0, 1.0, 3.0]))

        np.testing.assert_allclose(model.predict(X), np.full(4, 4.0))

    def test_oob_estimates_are_available_and_serialized(self) -> None:
        X = np.arange(24.0).reshape(-1, 1)
        y = X[:, 0] ** 2
        model = ml.RandomForestRegressor(
            n_estimators=32, random_state=23, n_jobs=3, oob_score=True
        )
        model.fit(X, y)
        self.assertEqual(model.oob_prediction_.shape, y.shape)
        self.assertTrue(np.isfinite(model.oob_score_))

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "forest.bin")
            model.save(path)
            restored = ml.RandomForestRegressor()
            restored.load(path)
        np.testing.assert_array_equal(restored.oob_prediction_, model.oob_prediction_)
        self.assertEqual(restored.oob_score_, model.oob_score_)

    def test_oob_requires_bootstrap(self) -> None:
        with self.assertRaises(ValueError):
            ml.RandomForestRegressor(bootstrap=False, oob_score=True)

    def test_oob_score_is_nan_when_no_rows_are_covered(self) -> None:
        model = ml.RandomForestRegressor(n_estimators=1, oob_score=True)
        model.fit(np.array([[1.0]]), np.array([2.0]))

        self.assertTrue(np.isnan(model.oob_prediction_[0]))
        self.assertTrue(np.isnan(model.oob_score_))

    def test_oob_partial_coverage_with_single_tree(self) -> None:
        X = np.arange(64.0).reshape(-1, 1)
        y = X[:, 0] ** 2
        model = ml.RandomForestRegressor(
            n_estimators=1,
            sample_ratio=0.25,
            random_state=53,
            oob_score=True,
        )
        model.fit(X, y)

        covered = np.isfinite(model.oob_prediction_)
        self.assertGreater(np.count_nonzero(covered), 0)
        self.assertLess(np.count_nonzero(covered), y.size)
        self.assertTrue(np.all(np.isnan(model.oob_prediction_[~covered])))
        self.assertTrue(np.isfinite(model.oob_score_))

    def test_oob_score_is_nan_when_only_one_row_is_covered(self) -> None:
        X = np.array([[0.0], [1.0]])
        y = np.array([2.0, 5.0])
        model = ml.RandomForestRegressor(
            n_estimators=1,
            sample_ratio=0.5,
            random_state=53,
            oob_score=True,
        )
        model.fit(X, y)

        covered = np.isfinite(model.oob_prediction_)
        self.assertEqual(np.count_nonzero(covered), 1)
        self.assertTrue(np.all(np.isfinite(model.oob_prediction_[covered])))
        self.assertTrue(np.all(np.isnan(model.oob_prediction_[~covered])))
        self.assertTrue(np.isnan(model.oob_score_))

    def test_rare_positive_sample_weights_with_small_bootstrap_ratio(self) -> None:
        rows = 256
        X = np.arange(rows, dtype=float).reshape(-1, 1)
        y = X[:, 0]
        sample_weight = np.zeros(rows)
        sample_weight[-1] = 1.0
        model = ml.RandomForestRegressor(
            n_estimators=5,
            sample_ratio=1.0 / rows,
            random_state=61,
        )
        model.fit(X, y, sample_weight=sample_weight)

        np.testing.assert_array_equal(model.predict(X), np.full(rows, rows - 1))


if __name__ == "__main__":
    unittest.main()
