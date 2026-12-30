"""Reproduce the acquisition sequence without fitting or training."""

import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))


class PlanTest(unittest.TestCase):
    def test_archived_sequence(self):
        coefficients = ROOT / "model" / "coefficients.json"
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "fit"
            out.mkdir()
            (out / "PARAMETERS.json").write_bytes(coefficients.read_bytes())
            import_module("05_plan").run(work, json.loads(coefficients.read_text()))
            actual = pd.read_csv(out / "ITERATIVE_PLAN.csv")
            expected = pd.read_csv(ROOT / "config" / "ITERATIVE_PLAN.csv")
            self.assertEqual(len(actual), 282)
            self.assertEqual(actual.total_cells.sum(), 500_000)
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-12)
