import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import reconcile, shapley


class AnalysisTests(unittest.TestCase):
    def test_reconciliation(self):
        policies = pd.DataFrame(dict(IDpol=[1, 2, 3], ClaimNb=[0, 2, 2]))
        amounts = pd.DataFrame(dict(IDpol=[2, 2, 3, 4], ClaimAmount=[3, 4, 5, 6]))
        linked, counts = reconcile(policies, amounts)
        self.assertEqual(linked["sum"].tolist(), [0, 7])
        self.assertEqual(counts["unmatched_claims"], 1)
        self.assertEqual(counts["mismatched_policies"], 1)
        self.assertEqual(counts["eligible_claims"], 2)
        with self.assertRaises(ValueError):
            reconcile(policies, amounts.assign(ClaimAmount=0))

    def test_shapley_splits_interaction(self):
        values = np.array([[1, 1], [3, 2], [4, 5], [8, 6]])
        np.testing.assert_allclose(shapley(values, 2), [[3, 4], [1, 4]])

    def test_published_evidence(self):
        report = json.loads((Path(__file__).resolve().parents[1] / "docs/assets/results.json").read_text())
        loss = report["loss"]
        for key in ("claims", "policies"):
            self.assertEqual(sum(loss["split_" + key]), loss["eligible_" + key])
        winner = min(loss["validation"], key=lambda m: loss["validation"][m]["gamma_deviance"])
        self.assertEqual(loss["selected"], winner)
        self.assertAlmostEqual(loss["expected"][winner] / loss["observed"] - 1, loss["relative_error"])
        self.assertAlmostEqual(loss["observed_mean"] * loss["split_claims"][2], loss["observed"])
        for model in report["shap"]["models"].values():
            self.assertLess(model["max_residual"], 1e-8)
