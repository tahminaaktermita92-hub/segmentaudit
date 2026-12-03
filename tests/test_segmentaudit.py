import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from segmentaudit import Thresholds, audit, make_policies, metrics as m  # noqa: E402
from segmentaudit.cli import main  # noqa: E402


class Metrics(unittest.TestCase):
    def test_auc_known_values(self):
        self.assertEqual(m.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(m.auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(m.auc([0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8]), 1.0)
        self.assertAlmostEqual(m.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertAlmostEqual(m.auc([0, 1], [0.5, 0.5]), 0.5)  # tie
        self.assertTrue(np.isnan(m.auc([1, 1], [0.2, 0.3])))

    def test_auc_matches_sklearn(self):
        try:
            from sklearn.metrics import roc_auc_score
        except ImportError:  # pragma: no cover
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 500)
        s = np.round(rng.random(500), 2)  # rounding forces ties
        self.assertAlmostEqual(m.auc(y, s), roc_auc_score(y, s), places=10)

    def test_ks(self):
        self.assertEqual(m.ks([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(m.ks([0, 1, 0, 1], [0.1, 0.1, 0.9, 0.9]), 0.0)

    def test_recall_and_calibration(self):
        self.assertAlmostEqual(m.recall([1, 1, 1, 0], [1, 0, 1, 1]), 2 / 3)
        self.assertAlmostEqual(m.calibration_ratio([1, 0, 0, 0], [0.25] * 4), 1.0)
        self.assertAlmostEqual(m.expected_calibration_error([1, 0, 1, 0], [0.5] * 4, bins=1), 0.0)
        self.assertAlmostEqual(m.expected_calibration_error([1, 1, 1, 1], [0.5] * 4, bins=2), 0.5)

    def test_psi(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
        self.assertLess(m.psi(a, b), 0.02)
        self.assertGreater(m.psi(a, b + 1.0), 0.25)
        self.assertAlmostEqual(m.psi(a, a), 0.0)

    def test_air_smd_z(self):
        self.assertAlmostEqual(m.adverse_impact_ratio(0.4, 0.5), 0.8)
        self.assertAlmostEqual(m.standardized_mean_difference([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertAlmostEqual(m.two_proportion_z(50, 100, 50, 100), 0.0)
        self.assertAlmostEqual(m.two_proportion_z(30, 100, 50, 100), -2.8868, places=3)


class Audit(unittest.TestCase):
    def test_clean_population_passes(self):
        rng = np.random.default_rng(1)
        n = 12000
        p = rng.beta(2, 8, n)
        df = pd.DataFrame({
            "score": p, "bad": (rng.random(n) < p).astype(int), "ok": (p < 0.3).astype(int),
            "g": rng.choice(["a", "b"], n), "seg": rng.choice(["x", "y", "z"], n),
        })
        res = audit(df, "score", "bad", "ok", groups=["g"], segments=["seg"])
        self.assertTrue(res.passed, [f.detail for f in res.findings])
        self.assertAlmostEqual(res.overall["obs_exp"], 1.0, delta=0.06)

    def test_planted_problems_are_found(self):
        res = audit(make_policies(20000), "score", "loss", "approved", groups=["age_band"], segments=["state", "tier"])
        found = {(f.dimension, f.slice, f.check) for f in res.findings}
        self.assertIn(("age_band", "18-29", "adverse_impact_ratio"), found)
        self.assertIn(("state", "TX", "auc_gap"), found)
        tx = res.tables["state"].set_index("state").loc["TX"]
        self.assertLess(tx["auc"], res.overall["auc"] - 0.05)
        air = res.tables["age_band"].set_index("age_band")["air"]
        self.assertLess(air["18-29"], 0.8)
        self.assertEqual(air.max(), 1.0)

    def test_period_drift_uses_baseline_and_only_periods_flag_psi(self):
        res = audit(make_policies(20000), "score", "loss", "approved", segments=["tier"], periods=["quarter"])
        psi_findings = [(f.dimension, f.slice) for f in res.findings if f.check == "psi"]
        self.assertEqual(psi_findings, [("quarter", "2026Q4")])
        q = res.tables["quarter"].set_index("quarter")["psi"]
        self.assertAlmostEqual(q["2026Q1"], 0.0)
        self.assertLess(q["2026Q2"], 0.05)

    def test_small_slices_not_flagged_and_reference_override(self):
        df = pd.DataFrame({
            "score": [0.9] * 10 + [0.1] * 400, "bad": [1] * 10 + [0] * 400,
            "ok": [0] * 10 + [1] * 400, "g": ["tiny"] * 10 + ["big"] * 400,
        })
        res = audit(df, "score", "bad", "ok", groups=["g"], reference={"g": "big"})
        self.assertFalse([f for f in res.findings if f.slice == "tiny"])
        res2 = audit(df, "score", "bad", "ok", groups=["g"], thresholds=Thresholds(min_n=5), reference={"g": "big"})
        self.assertTrue([f for f in res2.findings if f.slice == "tiny" and f.check == "adverse_impact_ratio"])

    def test_validation(self):
        df = pd.DataFrame({"score": [0.1, 0.2], "bad": [0, 2], "ok": [1, 1]})
        with self.assertRaises(ValueError):
            audit(df, "score", "bad", "ok")
        with self.assertRaises(KeyError):
            audit(df, "score", "bad", "missing")

    def test_outputs(self):
        res = audit(make_policies(4000), "score", "loss", "approved", groups=["age_band"], segments=["state"])
        md = res.to_markdown()
        self.assertIn("## By state", md)
        self.assertIn("## Findings", md)
        data = json.loads(res.to_json())
        self.assertEqual(data["passed"], False)
        self.assertEqual(len(data["tables"]["state"]), 5)


class Cli(unittest.TestCase):
    def test_run_and_fail_flag(self):
        with tempfile.TemporaryDirectory() as d:
            csv = os.path.join(d, "book.csv")
            make_policies(5000).to_csv(csv, index=False)
            out = os.path.join(d, "r.json")
            code = main(["run", csv, "--score", "score", "--label", "loss", "--favourable", "approved",
                         "--groups", "age_band", "--segments", "state,tier", "--out", out, "--fail-on-findings"])
            self.assertEqual(code, 1)
            with open(out, encoding="utf-8") as fh:
                self.assertTrue(json.load(fh)["findings"])


if __name__ == "__main__":
    unittest.main()
