import tempfile
import unittest
from pathlib import Path

import numpy as np

import ml_core as ml


class TestDecisionTreeRegressor(unittest.TestCase):
    def test_numeric_weights_pruning_path_and_serialization(self) -> None:
        X = np.arange(4.0).reshape(-1, 1)
        y = np.array([0.0, 0.0, 10.0, 10.0])
        tree = ml.DecisionTreeRegressor(ccp_alpha=0.0)
        path = tree.cost_complexity_pruning_path(X, y)
        np.testing.assert_allclose(path["ccp_alphas"], [0, 25])
        np.testing.assert_allclose(path["impurities"], [0, 25])
        self.assertFalse(tree.is_fitted)
        tree.fit(X, y)
        np.testing.assert_array_equal(tree.predict(X), y)
        np.testing.assert_allclose(tree.feature_importances_, [1.0])
        self.assertEqual(tree.score(X, y), 1.0)
        self.assertEqual(tree.decision_path(X).shape, (4, 3))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tree.bin")
            tree.save(path)
            restored = ml.DecisionTreeRegressor()
            restored.load(path)
            np.testing.assert_array_equal(restored.predict(X), y)
            self.assertEqual(restored.export_text(), tree.export_text())
            unfitted = ml.DecisionTreeRegressor(max_leaf_nodes=3)
            unfitted.save(path)
            restored.load(path)
            self.assertFalse(restored.is_fitted)
            self.assertEqual(restored.max_leaf_nodes, 3)

        X = np.ones((4, 1))
        tree.fit(X, np.array([0.0, 0.0, 0.0, 8.0]), [1.0, 1.0, 1.0, 3.0])
        self.assertEqual(tree.predict(X)[0], 4.0)

    def test_grouped_categories_and_missing(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan]])
        y = np.array([0.0, 10.0, 0.0, 10.0, 0.0])
        tree = ml.DecisionTreeRegressor(
            categorical_features=[0], group_categories=True, max_leaf_nodes=2
        )
        tree.fit(X, y)
        np.testing.assert_array_equal(tree.predict(X), y)
        self.assertIn("in {0, 2}", tree.export_text())
        self.assertEqual(tree.predict(np.array([[99.0]]))[0], 10.0)
        with self.assertRaises(ValueError):
            tree.fit(np.arange(11.0).reshape(-1, 1), np.arange(11.0) % 2)

    def test_numeric_missing_values_are_routed(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan], [np.nan]])
        y = np.array([0.0, 0.0, 10.0, 10.0, 0.0, 0.0])
        tree = ml.DecisionTreeRegressor(max_depth=1)
        tree.fit(X, y)
        np.testing.assert_array_equal(tree.predict(X), y)
        self.assertEqual(tree.predict(np.array([[np.nan]]))[0], 0.0)

        train_X = np.array([[0.0], [1.0], [2.0], [3.0]])
        train_y = np.array([0.0, 10.0, 10.0, 10.0])
        tree.fit(train_X, train_y)
        self.assertEqual(tree.predict(np.array([[np.nan]]))[0], 10.0)

    def test_ungrouped_categorical_split_with_missing_values(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [np.nan]])
        y = np.array([10.0, 0.0, 0.0, 10.0])
        tree = ml.DecisionTreeRegressor(categorical_features=[0], max_depth=1)
        tree.fit(X, y)

        np.testing.assert_array_equal(tree.predict(X), y)
        queries = np.array([[0.0], [2.0], [99.0], [np.nan]])
        np.testing.assert_array_equal(
            tree.predict(queries), np.array([10.0, 0.0, 0.0, 10.0])
        )

    def test_validation_and_limits(self) -> None:
        X = np.arange(4.0).reshape(-1, 1)
        y = np.array([0.0, 1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            ml.DecisionTreeRegressor(criterion="gini")
        with self.assertRaises(ValueError):
            ml.DecisionTreeRegressor(max_leaf_nodes=1)
        tree = ml.DecisionTreeRegressor(max_leaf_nodes=2)
        tree.fit(X, y)
        self.assertEqual(tree.node_count, 3)
        with self.assertRaises(ValueError):
            tree.fit(X, y, np.zeros(4))
        self.assertEqual(tree.node_count, 3)
        pruned = ml.DecisionTreeRegressor(ccp_alpha=100)
        pruned.fit(X, y)
        self.assertEqual(pruned.node_count, 1)


if __name__ == "__main__":
    unittest.main()
