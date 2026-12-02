import importlib.util
import unittest
from pathlib import Path


script = Path(__file__).resolve().parents[2] / "scripts" / "generate_all_benchmark.py"
spec = importlib.util.spec_from_file_location("benchmark_report", script)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkReportTests(unittest.TestCase):
    def test_missing_executable_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            benchmark.run_executable("/nonexistent/benchmark")

    def test_parser_rejects_missing_sequence_section(self):
        with self.assertRaisesRegex(ValueError, "Missing sequence section"):
            benchmark.parse_sequence_output("Benchmark completato!\n")

    def test_decision_tree_parser_and_validation(self):
        output = """DECISION TREE - Scaling con numero di campioni
----------------------------------------------------------------------
Samples Time_ms Accuracy Baseline
500 1.0 0.8 0.55
1000 2.0 0.82 0.54
5000 3.0 0.84 0.53
10000 4.0 0.85 0.52

DECISION TREE - Scaling con numero di feature
----------------------------------------------------------------------
Features Time_ms Accuracy Baseline
5 1.0 0.8 0.55
10 2.0 0.82 0.54
20 3.0 0.84 0.53
50 4.0 0.85 0.52

DECISION TREE - Impatto della profondita massima
----------------------------------------------------------------------
MaxDepth Time_ms Accuracy Baseline
2 1.0 0.8 0.55
4 2.0 0.82 0.54
6 3.0 0.84 0.53
8 4.0 0.85 0.52
"""
        parsed = benchmark.parse_decision_tree_output(output)
        benchmark.validate_result("decision_tree", parsed)
        self.assertEqual(len(parsed["max_depth"]), 4)

    def test_inference_output_requires_all_models_and_repetitions(self):
        header = "model,batch_size,calls,run,us_per_item,items_per_second,checksum\n"
        models = ("Ridge", "Logistic", "DecisionTree", "MLP",
                  "SimpleRNN", "LSTM", "GRU")
        rows = "".join(
            f"{model},1024,50,{run},1.0,1000000.0,1.0\n"
            for model in models for run in range(1, 6))
        benchmark.validate_inference_output(header + rows)
        with self.assertRaisesRegex(ValueError, "model set is incomplete"):
            benchmark.validate_inference_output(header + rows.replace("DecisionTree", "Unknown"))

    def test_classifier_comparison_requires_shared_split(self):
        output = """model,samples,train_samples,test_samples,features,time_ms,accuracy,baseline,configuration
DecisionTree,10000,8000,2000,10,120.0,0.84,0.51,max_depth=6
Dense,10000,8000,2000,10,2200.0,0.87,0.51,epochs=100
"""
        parsed = benchmark.parse_classifier_comparison_output(output)
        benchmark.validate_result("classifier_comparison", parsed)
        mismatched = output.replace("Dense,10000,8000,2000",
                                    "Dense,10000,7999,2001")
        with self.assertRaisesRegex(ValueError, "same dataset and split"):
            benchmark.parse_classifier_comparison_output(mismatched)

    def test_incomplete_or_unbalanced_measurements_are_rejected(self):
        incomplete = {section: [] for section in benchmark.EXPECTED["neural"]}
        with self.assertRaisesRegex(ValueError, "expected 5 rows"):
            benchmark.validate_result("neural", incomplete)
        row = {"samples": 100, "time_ms": 1.0, "accuracy": 1.0, "baseline": 1.0}
        data = {section: [row] * count for section, count in benchmark.EXPECTED["neural"].items()}
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            benchmark.validate_result("neural", data)

    def test_baseline_comparison_checks_case_and_threshold(self):
        baseline = {"linear": {"sample_scaling": [{"samples": 100, "time_ms": 10.0}]}}
        current = {"linear": {"sample_scaling": [{"samples": 100, "time_ms": 13.0}]}}
        self.assertEqual(len(benchmark.compare_baseline(current, baseline, 20)), 1)
        self.assertEqual(benchmark.compare_baseline(current, baseline, 30), [])
        current["linear"]["sample_scaling"][0]["samples"] = 200
        with self.assertRaisesRegex(ValueError, "Baseline case differs"):
            benchmark.compare_baseline(current, baseline, 20)

    def test_baseline_comparison_rejects_different_benchmark_categories(self):
        with self.assertRaisesRegex(ValueError, "categories differ"):
            benchmark.compare_baseline(
                {"linear": {}}, {"linear": {}, "classifier_comparison": {}}, 20)


if __name__ == "__main__":
    unittest.main()
