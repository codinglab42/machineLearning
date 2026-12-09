import unittest
from pathlib import Path

import ml_core as ml


class TestPythonModuleImport(unittest.TestCase):
    def test_module_reports_version_and_smoke_check(self):
        self.assertEqual(ml.__version__, "4.5.0")
        self.assertIn("v4.5.0 is working correctly", ml.test_library())
        self.assertTrue(ml.check_version().startswith("v4.5.0"))
        project_root = Path(__file__).resolve().parents[2]
        module_parents = Path(ml.__file__).resolve().parents
        self.assertTrue(
            any((project_root / name).resolve() in module_parents
                for name in ("build", "build-dev"))
        )