import tempfile
import unittest
from pathlib import Path

import numpy as np

import ml_core as ml


class TestDecisionTreeClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
        self.y = np.array([10.0, 10.0, -5.0, -5.0, 2.0, 2.0])

    def test_multiclass_fit_predict_and_probability_columns(self) -> None:
        model = ml.DecisionTreeClassifier()
        model.fit(self.X, self.y)

        np.testing.assert_array_equal(model.classes_, [-5.0, 2.0, 10.0])
        np.testing.assert_array_equal(model.predict(self.X), self.y)
        probabilities = model.predict_proba(self.X)
        self.assertEqual(probabilities.shape, (6, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertEqual(model.score(self.X, self.y), 1.0)
        self.assertTrue(model.is_fitted)

    def test_non_contiguous_features_and_column_target(self) -> None:
        features = np.column_stack((self.X[:, 0], np.arange(6.0)))[::2].astype(
            np.float32
        )
        labels = self.y[::2, None]
        model = ml.DecisionTreeClassifier()
        model.fit(features, labels)

        np.testing.assert_array_equal(model.predict(features), labels[:, 0])
        self.assertEqual(model.predict_proba(features).shape, (3, 3))

        fortran_features = np.asfortranarray(features, dtype=np.float64)
        np.testing.assert_array_equal(
            model.predict(fortran_features),
            labels[:, 0],
        )

    def test_mixed_leaf_probabilities_and_single_class(self) -> None:
        features = np.ones((4, 1))
        labels = np.array([0.0, 0.0, 0.0, 1.0])
        model = ml.DecisionTreeClassifier()
        model.fit(features, labels)
        np.testing.assert_allclose(
            model.predict_proba(features),
            np.tile([0.75, 0.25], (4, 1)),
        )
        np.testing.assert_array_equal(model.predict(features), np.zeros(4))

        single_class = ml.DecisionTreeClassifier()
        single_class.fit(features, np.full(4, 7.0))
        np.testing.assert_array_equal(single_class.classes_, [7.0])
        np.testing.assert_array_equal(single_class.predict(features), np.full(4, 7.0))
        np.testing.assert_array_equal(single_class.predict_proba(features), np.ones((4, 1)))

    def test_rejects_invalid_data_and_unfitted_prediction(self) -> None:
        model = ml.DecisionTreeClassifier()
        with self.assertRaises(RuntimeError):
            model.predict(self.X)

        with self.assertRaises(ValueError):
            model.fit(self.X, np.array([0.0, 1.0]))
        with self.assertRaises(ValueError):
            model.fit(self.X, np.array([0.0, np.nan, 0.0, 1.0, 1.0, 1.0]))

        invalid_features = self.X.copy()
        invalid_features[0, 0] = np.inf
        with self.assertRaises(ValueError):
            model.fit(invalid_features, self.y)

    def test_constructor_validates_hyperparameters(self) -> None:
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(max_depth=-2)
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(min_samples_split=1)
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(min_samples_leaf=0)

    def test_save_load_preserves_fitted_and_unfitted_states(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "decision_tree.bin"

            unfitted = ml.DecisionTreeClassifier(max_depth=3, min_samples_leaf=2)
            unfitted.save(str(path))
            restored_unfitted = ml.DecisionTreeClassifier()
            restored_unfitted.load(str(path))
            self.assertFalse(restored_unfitted.is_fitted)
            self.assertEqual(restored_unfitted.max_depth, 3)
            self.assertEqual(restored_unfitted.min_samples_leaf, 2)
            with self.assertRaises(RuntimeError):
                restored_unfitted.predict(self.X)

            model = ml.DecisionTreeClassifier()
            model.fit(self.X, self.y)
            model.save(str(path))
            restored = ml.DecisionTreeClassifier()
            restored.load(str(path))

        np.testing.assert_array_equal(restored.classes_, model.classes_)
        np.testing.assert_array_equal(restored.predict(self.X), model.predict(self.X))
        np.testing.assert_array_equal(
            restored.predict_proba(self.X),
            model.predict_proba(self.X),
        )


if __name__ == "__main__":
    unittest.main()
