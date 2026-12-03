import unittest

import numpy as np

import ml_core as ml


def weakest_link_partition(paths, y, weights, criterion, threshold):
    children = [set() for _ in range(paths.shape[1])]
    for row in paths:
        visited = np.flatnonzero(row)
        for parent, child in zip(visited, visited[1:]):
            children[parent].add(child)

    node_costs = []
    for node in range(paths.shape[1]):
        mask = paths[:, node] != 0
        node_y = y[mask]
        node_weights = weights[mask]
        if criterion == "squared_error":
            mean = np.average(node_y, weights=node_weights)
            cost = np.sum(node_weights * (node_y - mean) ** 2)
        else:
            class_weights = np.array([
                np.sum(node_weights[node_y == label]) for label in np.unique(node_y)
            ])
            probabilities = class_weights / np.sum(class_weights)
            impurity = (1 - np.sum(probabilities ** 2) if criterion == "gini"
                        else -np.sum(probabilities * np.log(probabilities)))
            cost = np.sum(node_weights) * impurity
        node_costs.append(cost)

    pruned = set()
    while True:
        candidates = []

        def visit(node):
            if not children[node] or node in pruned:
                return node_costs[node], 1
            subtrees = [visit(child) for child in children[node]]
            cost = sum(subtree[0] for subtree in subtrees)
            leaves = sum(subtree[1] for subtree in subtrees)
            alpha = (node_costs[node] - cost) / (weights.sum() * (leaves - 1))
            candidates.append((alpha, node))
            return cost, leaves

        visit(0)
        if not candidates or min(candidates)[0] > threshold:
            break
        pruned.add(min(candidates)[1])

    leaf_ids = []
    for row in paths:
        visited = np.flatnonzero(row)
        leaf_ids.append(next((node for node in visited if node in pruned), visited[-1]))
    leaf_ids = np.array(leaf_ids)
    return leaf_ids[:, None] == leaf_ids[None, :]


class TestDecisionTreePruningConsistency(unittest.TestCase):
    def test_returned_thresholds_and_adjacent_values(self) -> None:
        X = np.arange(9.0).reshape(-1, 1)
        y = np.array([0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=float)
        for model_type in (ml.DecisionTreeClassifier, ml.DecisionTreeRegressor):
            path = model_type().cost_complexity_pruning_path(X, y)
            self.assertEqual(len(path["ccp_alphas"]), 3)
            for index, alpha in enumerate(path["ccp_alphas"][1:], start=1):
                for threshold, expected_nodes in (
                    (np.nextafter(alpha, -np.inf), (9, 5)[index - 1]),
                    (alpha, (5, 1)[index - 1]),
                    (np.nextafter(alpha, np.inf), (5, 1)[index - 1]),
                ):
                    with self.subTest(model=model_type.__name__, alpha=threshold):
                        model = model_type(ccp_alpha=float(threshold))
                        model.fit(X, y)
                        self.assertEqual(model.node_count, expected_nodes)

    def test_equal_weakest_links_are_all_pruned(self) -> None:
        cases = (
            (ml.DecisionTreeClassifier, [0, 1, 0, 0, 1, 1, 0, 1], 11, 3),
            (ml.DecisionTreeRegressor, [0, 0, 1, 0, 1, 0], 9, 1),
        )
        for model_type, labels, before, after in cases:
            X = np.arange(len(labels), dtype=float).reshape(-1, 1)
            y = np.array(labels, dtype=float)
            alphas = model_type().cost_complexity_pruning_path(X, y)["ccp_alphas"]
            self.assertEqual(alphas[1], alphas[2])
            for threshold, expected in ((np.nextafter(alphas[1], -np.inf), before),
                                        (alphas[1], after)):
                with self.subTest(model=model_type.__name__, alpha=threshold):
                    model = model_type(ccp_alpha=float(threshold))
                    model.fit(X, y)
                    self.assertEqual(model.node_count, expected)

    def test_path_matches_fitted_leaf_impurities(self) -> None:
        for seed in range(12):
            rng = np.random.default_rng(seed)
            X = np.column_stack((rng.integers(0, 4, 20), rng.integers(0, 8, 20))).astype(float)
            X[rng.choice(len(X), 3, replace=False), seed % 2] = np.nan
            weights = rng.integers(1, 5, len(X)).astype(float)
            labels = rng.integers(0, 3, len(X)).astype(float)
            targets = rng.integers(-4, 5, len(X)).astype(float)

            for model_type, y, criterion, class_weights in (
                (ml.DecisionTreeClassifier, labels, "gini", {0: 1.0, 1: 2.0, 2: 3.0}),
                (ml.DecisionTreeClassifier, labels, "entropy", {0: 1.0, 1: 2.0, 2: 3.0}),
                (ml.DecisionTreeRegressor, targets, "squared_error", None),
            ):
                options = {
                    "criterion": criterion,
                    "categorical_features": [0],
                    "group_categories": seed % 2 == 0,
                    "max_leaf_nodes": 6 if seed % 3 == 0 else None,
                    "max_features": 1 if seed % 3 == 1 else None,
                    "random_state": 17,
                }
                if class_weights is not None:
                    options["class_weight"] = class_weights
                    effective_weights = weights * np.array([class_weights[label] for label in y])
                else:
                    effective_weights = weights

                path = model_type(**options).cost_complexity_pruning_path(X, y, weights)
                alphas = path["ccp_alphas"]
                impurities = path["impurities"]
                self.assertTrue(np.all(np.diff(alphas) >= 0))
                self.assertTrue(np.all(np.diff(impurities) >= -1e-12))
                initial = model_type(**options)
                initial.fit(X, y, weights)
                leaves = (initial.node_count + 1) // 2
                removed = []
                for index in range(1, len(alphas)):
                    self.assertGreater(alphas[index], 0)
                    count = (impurities[index] - impurities[index - 1]) / alphas[index]
                    self.assertAlmostEqual(count, round(count), places=6)
                    removed.append(round(count))

                thresholds = {0.0}
                for alpha in alphas[1:]:
                    thresholds.update((np.nextafter(alpha, -np.inf), alpha,
                                       np.nextafter(alpha, np.inf)))
                for threshold in sorted(thresholds):
                    with self.subTest(seed=seed, criterion=criterion, alpha=threshold):
                        model = model_type(ccp_alpha=float(threshold), **options)
                        model.fit(X, y, weights)
                        stage = np.searchsorted(alphas, threshold, side="right") - 1
                        expected_leaves = leaves - sum(removed[:stage])
                        self.assertEqual(model.node_count, 2 * expected_leaves - 1)
                        if class_weights is None:
                            cost = (y - model.predict(X)) ** 2
                        else:
                            probabilities = model.predict_proba(X)
                            if criterion == "gini":
                                cost = 1 - np.sum(probabilities ** 2, axis=1)
                            else:
                                log_probabilities = np.zeros_like(probabilities)
                                np.log(probabilities, out=log_probabilities,
                                       where=probabilities > 0)
                                cost = -np.sum(probabilities * log_probabilities, axis=1)
                        impurity = np.average(cost, weights=effective_weights)
                        self.assertAlmostEqual(impurity, impurities[stage], places=10)

                for lower, upper in zip(alphas[:-1], alphas[1:]):
                    threshold = lower + (upper - lower) / 2
                    if not lower < threshold < upper:
                        continue
                    with self.subTest(seed=seed, criterion=criterion, midpoint=threshold):
                        expected = weakest_link_partition(
                            initial.decision_path(X), y, effective_weights,
                            criterion, threshold
                        )
                        model = model_type(ccp_alpha=float(threshold), **options)
                        model.fit(X, y, weights)
                        paths = model.decision_path(X)
                        leaf_ids = np.array([np.flatnonzero(row)[-1] for row in paths])
                        np.testing.assert_array_equal(
                            leaf_ids[:, None] == leaf_ids[None, :], expected
                        )


if __name__ == "__main__":
    unittest.main()
