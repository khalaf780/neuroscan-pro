"""Smoke tests that need neither torch nor the dataset (static checks on app.py)."""
import ast
import pathlib
import re
import unittest

APP = pathlib.Path(__file__).resolve().parent.parent / "app.py"


class SmokeTest(unittest.TestCase):
    def setUp(self):
        self.source = APP.read_text(encoding="utf-8")

    def test_parses(self):
        ast.parse(self.source)

    def test_defines_expected_classes(self):
        names = {n.name for n in ast.parse(self.source).body if isinstance(n, ast.ClassDef)}
        self.assertTrue({"AttentionBlock", "AttentionUNet", "BrainMRIDataset"} <= names)

    def test_no_hardcoded_windows_paths(self):
        self.assertIsNone(re.search(r"[A-Za-z]:\\\\Users", self.source))

    def test_paths_are_configurable(self):
        self.assertIn('os.environ.get("DATA_DIR"', self.source)
        self.assertIn('os.environ.get("MODEL_PATH"', self.source)


if __name__ == "__main__":
    unittest.main()
