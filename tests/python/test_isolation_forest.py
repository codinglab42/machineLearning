import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ml_core as ml


class TestIsolationForest(unittest.TestCase):
    def test_anomalies_score_higher_and_parallel_fit_is_deterministic(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(200, 2))
        points = np.array([[0.0, 0.0], [15.0, 15.0]])
        models = [ml.IsolationForest(n_estimators=50, random_state=7, n_jobs=jobs)
                  for jobs in (1, 3)]
        for model in models:
            model.fit(train)
        scores = models[0].anomaly_score(points)
        self.assertGreater(scores[1], scores[0])
        np.testing.assert_array_equal(scores, models[1].anomaly_score(points))
        self.assertTrue(np.all((scores > 0) & (scores <= 1)))

    def test_small_samples_identical_rows_and_input_validation(self):
        model = ml.IsolationForest(n_estimators=3, max_samples=10)
        X = np.ones((3, 2))
        with self.assertRaises(RuntimeError):
            model.anomaly_score(X)
        model.fit(X)
        np.testing.assert_allclose(model.anomaly_score(X), 0.5)
        for invalid in (np.ones((1, 2)), np.empty((0, 2)), np.ones((2, 0)),
                        np.array([[0, np.inf], [1, 2]]),
                        np.array([[0, np.nan], [1, 2]])):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    model.fit(invalid)
                np.testing.assert_allclose(model.anomaly_score(X), 0.5)
        for invalid in (np.ones(2), np.ones((2, 3)), np.array([[0.0, np.nan]])):
            with self.assertRaises(ValueError):
                model.anomaly_score(invalid)
        for kwargs in ({"n_estimators": 0}, {"max_samples": 1},
                       {"max_samples": 0}, {"n_jobs": 0}):
            with self.assertRaises(ValueError):
                ml.IsolationForest(**kwargs)

    def test_serialization_round_trip_and_corruption_preserve_model(self):
        X = np.arange(60.0).reshape(30, 2)
        model = ml.IsolationForest(n_estimators=4, max_samples=8, random_state=9)
        model.fit(X)
        expected = model.anomaly_score(X)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            model.save(str(path))
            original = path.read_bytes()
            restored = ml.IsolationForest()
            restored.load(str(path))
            np.testing.assert_array_equal(restored.anomaly_score(X), expected)
            self.assertEqual(restored.max_samples, 8)
            invalid_tree = bytearray(original)
            struct.pack_into("=q", invalid_tree, 68, 999)
            for damaged in (b"", original[:6], original[:-1],
                            original[:12] + struct.pack("=I", 99) + original[16:],
                            original[:8] + b"bad!" + original[12:], invalid_tree):
                path.write_bytes(damaged)
                with self.assertRaises(RuntimeError):
                    restored.load(str(path))
                np.testing.assert_array_equal(restored.anomaly_score(X), expected)


if __name__ == "__main__":
    unittest.main()
