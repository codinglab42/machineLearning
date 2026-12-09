import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_predictive_maintenance.py"
spec = importlib.util.spec_from_file_location("benchmark_predictive_maintenance", SCRIPT)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class TestPredictiveMaintenanceBenchmark(unittest.TestCase):
    def test_splits_respect_assets_cycles_and_label_availability(self) -> None:
        samples = benchmark.generate_samples(42)
        for scenario in ("observed_assets", "unseen_assets"):
            splits = benchmark.assign_splits(samples, scenario, 42)
            groups = {
                split: {row["asset"] for row, assigned in zip(samples, splits)
                        if assigned == split}
                for split in ("train", "validation", "test")
            }
            if scenario == "unseen_assets":
                self.assertFalse(groups["train"] & groups["validation"])
                self.assertFalse(groups["train"] & groups["test"])
                self.assertFalse(groups["validation"] & groups["test"])
            else:
                self.assertEqual(groups["train"], groups["test"])

            for row, split in zip(samples, splits):
                cycle_start = row["cycle"] * benchmark.CYCLE_LENGTH
                self.assertGreaterEqual(row["window_start"], cycle_start)
                self.assertLessEqual(row["target_end"], row["failure_time"])
                self.assertEqual(
                    row["label"],
                    int(row["failure_time"] <= row["prediction_time"] + benchmark.HORIZON),
                )
                if split == "train":
                    self.assertLess(row["label_available"], 192)
                elif split == "validation":
                    self.assertGreaterEqual(row["window_start"], 192)
                    self.assertLess(row["label_available"], 256)
                elif split == "test":
                    self.assertGreaterEqual(row["window_start"], 256)

    def test_average_precision_ties_and_undefined_metrics(self) -> None:
        labels = np.array([1, 0, 1])
        scores = np.array([0.9, 0.9, 0.1])
        result = benchmark.classification_metrics(labels, scores, 0.9)
        self.assertAlmostEqual(result["average_precision"], 7 / 12)
        self.assertEqual(result["confusion"], {"tp": 1, "fp": 1, "fn": 1, "tn": 0})
        self.assertEqual(benchmark.select_threshold(labels, scores), 0.1)
        empty_predictions = benchmark.classification_metrics([0, 0], [0.1, 0.2], 0.9)
        self.assertIsNone(empty_predictions["precision"])
        self.assertIsNone(empty_predictions["recall"])
        self.assertIsNone(empty_predictions["f1"])
        self.assertIsNone(empty_predictions["average_precision"])
        self.assertIn("average_precision", empty_predictions["undefined"])
        with self.assertRaises(ValueError):
            benchmark.select_threshold([0, 0], [0.1, 0.2])

    def test_run_saves_reproducible_predictions_and_validation_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            report = benchmark.run_benchmark(first, 42)
            repeated = benchmark.run_benchmark(second, 42)
            self.assertEqual(report["generator"]["samples_sha256"],
                             repeated["generator"]["samples_sha256"])
            for scenario in ("observed_assets", "unseen_assets"):
                with (first / f"{scenario}.csv").open(newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual((first / f"{scenario}.csv").read_bytes(),
                                 (second / f"{scenario}.csv").read_bytes())
                for name, result in report["scenarios"][scenario]["models"].items():
                    validation = [row for row in rows if row["split"] == "validation"]
                    threshold = benchmark.select_threshold(
                        [int(row["label"]) for row in validation],
                        [float(row[f"{name}_score"]) for row in validation],
                    )
                    self.assertEqual(result["threshold"], threshold)
                    self.assertEqual(result["results"],
                                     repeated["scenarios"][scenario]["models"][name]["results"])
            with (first / "report.json").open(encoding="utf-8") as file:
                self.assertEqual(json.load(file)["seed"], 42)
            with self.assertRaises(FileExistsError):
                benchmark.run_benchmark(first, 42)


if __name__ == "__main__":
    unittest.main()
