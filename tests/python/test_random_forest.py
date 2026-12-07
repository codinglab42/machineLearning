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


if __name__ == "__main__":
    unittest.main()
