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

    def test_missing_values_are_routed_by_the_learned_side(self) -> None:
        features = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan], [np.nan]])
        labels = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        model = ml.DecisionTreeClassifier()
        model.fit(features, labels)

        np.testing.assert_array_equal(model.predict(features), labels)
        self.assertEqual(model.predict(np.array([[np.nan]]))[0], 0.0)

    def test_categorical_features_split_by_equality(self) -> None:
        features = np.array([[0.0], [1.0], [2.0], [0.0], [1.0], [2.0]])
        labels = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        model = ml.DecisionTreeClassifier(max_depth=1, categorical_features=[0])
        model.fit(features, labels)

        self.assertEqual(list(model.categorical_features), [0])
        np.testing.assert_array_equal(model.predict(features), labels)
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(categorical_features=[-1])

    def test_sample_weight_and_feature_importances(self) -> None:
        features = np.ones((4, 1))
        labels = np.array([0.0, 0.0, 0.0, 1.0])
        model = ml.DecisionTreeClassifier()
        model.fit(features, labels, sample_weight=np.array([1.0, 1.0, 1.0, 3.0]))
        np.testing.assert_allclose(model.predict_proba(features)[0], [0.5, 0.5])
        with self.assertRaises(ValueError):
            model.fit(features, labels, sample_weight=np.array([1.0, 1.0]))

        two_features = np.column_stack((np.arange(6.0), np.full(6, 5.0)))
        model.fit(two_features, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))
        np.testing.assert_allclose(model.feature_importances_, [1.0, 0.0])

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

    def test_entropy_and_pruning(self) -> None:
        entropy = ml.DecisionTreeClassifier(criterion="entropy")
        entropy.fit(self.X, self.y)
        self.assertEqual(entropy.criterion, "entropy")

        full = ml.DecisionTreeClassifier()
        full.fit(self.X, self.y)
        pruned = ml.DecisionTreeClassifier(ccp_alpha=10.0)
        pruned.fit(self.X, self.y)
        self.assertEqual(pruned.node_count, 1)
        self.assertLessEqual(pruned.node_count, full.node_count)

    def test_invalid_criterion_and_alpha(self) -> None:
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(criterion="mse")
        with self.assertRaises(Exception):
            ml.DecisionTreeClassifier(ccp_alpha=-1.0)

    def test_growth_limits(self) -> None:
        full = ml.DecisionTreeClassifier()
        full.fit(self.X, self.y)
        limited = ml.DecisionTreeClassifier(min_impurity_decrease=10.0)
        limited.fit(self.X, self.y)
        self.assertEqual(limited.node_count, 1)

        first = ml.DecisionTreeClassifier(max_features=1, random_state=7)
        second = ml.DecisionTreeClassifier(max_features=1, random_state=7)
        first.fit(self.X, self.y)
        second.fit(self.X, self.y)
        np.testing.assert_array_equal(
            first.predict_proba(self.X), second.predict_proba(self.X)
        )
        self.assertEqual(first.max_features, 1)
        self.assertIsNone(full.max_features)
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(max_features=0)
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(min_impurity_decrease=-1.0)

    def test_decision_path_and_export_text(self) -> None:
        model = ml.DecisionTreeClassifier()
        with self.assertRaises(RuntimeError):
            model.decision_path(self.X)
        with self.assertRaises(RuntimeError):
            model.export_text()
        model.fit(self.X, self.y)
        path = model.decision_path(self.X)
        self.assertEqual(path.shape, (len(self.X), model.node_count))
        np.testing.assert_array_equal(path[:, 0], np.ones(len(self.X)))
        self.assertTrue(np.all(path.sum(axis=1) >= 2))
        text = model.export_text()
        self.assertIn("node 0: feature[0]", text)
        self.assertIn("probabilities=[", text)
        with tempfile.TemporaryDirectory() as directory:
            filename = str(Path(directory) / "tree.bin")
            model.save(filename)
            restored = ml.DecisionTreeClassifier()
            restored.load(filename)
            np.testing.assert_array_equal(restored.decision_path(self.X), path)
            self.assertEqual(restored.export_text(), text)

    def test_class_weight_and_serialization(self) -> None:
        features = np.ones((4, 1))
        labels = np.array([0.0, 0.0, 0.0, 1.0])
        balanced = ml.DecisionTreeClassifier(class_weight="balanced")
        balanced.fit(features, labels)
        np.testing.assert_allclose(balanced.predict_proba(features)[0], [0.5, 0.5])

        model = ml.DecisionTreeClassifier(class_weight={0: 2, 1: 3})
        sample_weight = np.array([1.0, 1.0, 1.0, 2.0])
        model.fit(features, labels, sample_weight=sample_weight)
        np.testing.assert_allclose(model.predict_proba(features)[0], [0.5, 0.5])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tree.bin")
            model.save(path)
            restored = ml.DecisionTreeClassifier()
            restored.load(path)
            self.assertEqual(restored.class_weight, {0: 2, 1: 3})
            restored.fit(features, labels, sample_weight=sample_weight)
            np.testing.assert_allclose(restored.predict_proba(features),
                                       model.predict_proba(features))
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(class_weight={0: -1})
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(class_weight={})
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(class_weight={0: 1}).fit(features, labels)

    def test_max_leaf_nodes(self) -> None:
        features = np.arange(9.0).reshape(-1, 1)
        labels = np.array([0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=float)
        model = ml.DecisionTreeClassifier(max_leaf_nodes=3)
        model.fit(features, labels)
        self.assertEqual(model.node_count, 5)
        self.assertEqual(model.max_leaf_nodes, 3)
        self.assertEqual(model.decision_path(features)[0].sum(), 2)
        self.assertEqual(model.decision_path(features)[6].sum(), 3)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tree.bin")
            model.save(path)
            restored = ml.DecisionTreeClassifier()
            restored.load(path)
            self.assertEqual(restored.max_leaf_nodes, 3)
            np.testing.assert_array_equal(restored.predict(features),
                                          model.predict(features))
        with self.assertRaises(ValueError):
            ml.DecisionTreeClassifier(max_leaf_nodes=1)
        self.assertIsNone(ml.DecisionTreeClassifier().max_leaf_nodes)

    def test_leaf_limit_with_missing_values_and_weights(self) -> None:
        features = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan], [np.nan]])
        labels = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        options = {"class_weight": {0.0: 1.0, 1.0: 2.0}}
        limited = ml.DecisionTreeClassifier(max_leaf_nodes=2, **options)
        reference = ml.DecisionTreeClassifier(max_depth=1, **options)
        weights = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 1.0])
        limited.fit(features, labels, sample_weight=weights)
        reference.fit(features, labels, sample_weight=weights)
        np.testing.assert_array_equal(limited.predict(features),
                                      reference.predict(features))
        np.testing.assert_allclose(limited.predict_proba(features),
                                   reference.predict_proba(features))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tree.bin")
            ml.DecisionTreeClassifier(max_leaf_nodes=3).save(path)
            restored = ml.DecisionTreeClassifier()
            restored.load(path)
            self.assertFalse(restored.is_fitted)
            self.assertEqual(restored.max_leaf_nodes, 3)

    def test_grouped_categories(self) -> None:
        features = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan]])
        labels = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
        tree = ml.DecisionTreeClassifier(
            max_leaf_nodes=2, categorical_features=[0], group_categories=True
        )
        tree.fit(features, labels)
        np.testing.assert_array_equal(tree.predict(features), labels)
        self.assertIn("in {0, 2}", tree.export_text())
        self.assertEqual(tree.predict(np.array([[99.0]]))[0], 1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tree.bin")
            tree.save(path)
            restored = ml.DecisionTreeClassifier()
            restored.load(path)
            self.assertTrue(restored.group_categories)
            np.testing.assert_array_equal(restored.predict(features), labels)
            self.assertEqual(restored.export_text(), tree.export_text())
        too_many = np.arange(11.0).reshape(-1, 1)
        with self.assertRaises(ValueError):
            tree.fit(too_many, np.arange(11) % 2)

    def test_cost_complexity_pruning_path(self) -> None:
        features = np.arange(9.0).reshape(-1, 1)
        labels = np.array([0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=float)
        model = ml.DecisionTreeClassifier(ccp_alpha=10.0)
        path = model.cost_complexity_pruning_path(features, labels)
        np.testing.assert_allclose(path["ccp_alphas"], [0, 5 / 54, 7 / 54])
        np.testing.assert_allclose(path["impurities"], [0, 5 / 27, 4 / 9])
        self.assertFalse(model.is_fitted)
        model.fit(features, labels)
        predictions = model.predict(features)
        model.cost_complexity_pruning_path(features, labels)
        np.testing.assert_array_equal(model.predict(features), predictions)
        with self.assertRaises(ValueError):
            model.cost_complexity_pruning_path(features, labels, np.ones(2))


if __name__ == "__main__":
    unittest.main()
