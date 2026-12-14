"""Fast checks for package imports, moved builders, and scratch-file boundaries."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import nbformat
import numpy as np
import pandas as pd

from auction_volume import modeling_utils
from auction_volume.intraday_metrics import circular_weights, statistics
from auction_volume.intraday_sprint.day_types import day_type
from auction_volume.paths import PROJECT_ROOT, find_project_root


class RepositoryLayoutTests(unittest.TestCase):
    def test_helpers_import_without_notebook_working_directory(self):
        old = Path.cwd()
        try:
            with TemporaryDirectory() as folder:
                os.chdir(folder)
                from auction_volume import regime_utils
                from auction_volume.intraday_sprint import intraday_harness, track3_features

                self.assertEqual(find_project_root(), PROJECT_ROOT)
                self.assertEqual(regime_utils._project_root(), PROJECT_ROOT)
                self.assertEqual(intraday_harness.ROOT, PROJECT_ROOT)
                self.assertEqual(track3_features.REBALANCE.parent.parent, PROJECT_ROOT / "blackrock_data")
        finally:
            os.chdir(old)

    def test_preprocessing_and_ridge_helpers(self):
        frame = pd.DataFrame({"x": [1.0, np.nan, 3.0, 5.0], "event": [0, 1, 0, 1], "group": ["a", "b", "a", "b"]})
        args = (["x"], ["event"], ["group"])
        matrix, params = modeling_utils.fit_preprocessor(frame, *args)
        np.testing.assert_allclose(matrix, modeling_utils.apply_preprocessor(frame, params, *args))
        self.assertTrue(np.isfinite(matrix).all())
        target = np.array([10.0, 20.0, 30.0, 40.0])
        prediction = modeling_utils.predict_ridge(matrix, modeling_utils.fit_ridge(matrix, target, 0.1))
        self.assertEqual(modeling_utils.forecast_metrics(target, prediction)["observations"], 4)

    def test_extracted_metrics_aggregate_before_dividing(self):
        totals = np.array([[2, 100, 8, 2, 20, 10, 80, 90], [1, 900, 9, 1, 90, 180, 810, 1080]], float)
        result = statistics(totals.sum(axis=0))
        self.assertAlmostEqual(result[0, 0], np.sqrt(17 / 3))
        self.assertAlmostEqual(result[1, 1], 190 / 1000)
        self.assertAlmostEqual(result[0, 2], -0.11)
        self.assertAlmostEqual(result[0, 3], 0.11)

    def test_extracted_bootstrap_preserves_sample_size(self):
        weights = circular_weights(7, 3, 30, 42)
        np.testing.assert_array_equal(weights.sum(axis=1), np.full(30, 7))
        np.testing.assert_array_equal(weights, circular_weights(7, 3, 30, 42))

    def test_day_type_priority(self):
        dates = pd.date_range("2025-01-01", periods=3)
        frame = pd.DataFrame({"date": dates, "is_last_trading_day_month": [True, True, False], "quarterly_options_expiry": [True, False, False], "monthly_options_expiry": [True, True, False]})
        calendar = pd.DataFrame({"russell": [1, 0, 0], "msci": [0, 0, 0], "sp_rebal": [0, 0, 0]}, index=dates)
        self.assertEqual(day_type(frame, calendar).tolist(), ["russell", "month_end", "normal"])

    def test_scratch_rules_preserve_deliverables(self):
        ignored = ["tmp/preview.png", "final presentation/.build/probe.mjs", "final presentation/.chart-data-test/data.csv", "outputs/experiments/example/.matplotlib/cache.json", "output/pdf/preview-1.png"]
        retained = ["output/pdf/Final_Report.pdf", "output/pdf/Final_Report.tex", "outputs/experiments/example/summary.csv", "src/auction_volume/modeling_utils.py"]
        check = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], cwd=PROJECT_ROOT, input="\n".join(ignored + retained) + "\n", text=True, capture_output=True, check=False)
        self.assertEqual(set(check.stdout.splitlines()), set(ignored), check.stderr)

    def test_builders_write_notebooks_to_the_analysis_directories(self):
        # Builders execute in a miniature checkout so saved research outputs stay intact.
        with TemporaryDirectory(prefix="auction-builders-") as folder:
            root = Path(folder)
            shutil.copytree(PROJECT_ROOT / "scripts", root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
            (root / "notebooks").mkdir()
            (root / "master_research").mkdir()
            builders = sorted((root / "scripts").glob("build_notebook_*.py"))
            builders += [root / "scripts/build_eda_notebooks.py", root / "scripts/build_master_empirical_research.py"]
            for builder in builders:
                run = subprocess.run([sys.executable, str(builder)], cwd=root, text=True, capture_output=True, timeout=30)
                self.assertEqual(run.returncode, 0, f"{builder.name}: {run.stderr}")
            notebooks = list((root / "notebooks").glob("*.ipynb"))
            self.assertEqual(len(notebooks), 22)
            self.assertFalse(list((root / "scripts").glob("*.ipynb")))
            self.assertTrue((root / "master_research/13_auction_volume_empirical_literature_study.ipynb").is_file())
            for path in notebooks:
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                for cell in notebook.cells:
                    self.assertNotIn("from notebooks.", cell.source)


if __name__ == "__main__":
    unittest.main()
