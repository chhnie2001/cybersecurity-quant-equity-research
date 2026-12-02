"""Offline tests for the allocation used by the backtest notebook."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
from portfolio_weights import capped_weights


class CappedWeightsTests(unittest.TestCase):
    def test_redistributes_excess_without_rebreaching_cap(self):
        weights = capped_weights([100, 6, 3, 2, 1], 0.25)
        np.testing.assert_allclose(weights, [0.25, 0.25, 0.25, 1/6, 1/12])
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertTrue((weights <= 0.25).all())

    def test_holds_cash_when_too_few_names(self):
        np.testing.assert_allclose(capped_weights([10, 1], 0.25), [0.25, 0.25])

    def test_handles_empty_and_zero_scores(self):
        self.assertEqual(capped_weights([], 0.25).size, 0)
        np.testing.assert_allclose(capped_weights([0]*5, 0.25), [0.2]*5)

    def test_notebook_all_cash_month_retains_liquidation_cost(self):
        notebook = json.loads((NOTEBOOKS / "04_strategy_backtest.ipynb").read_text())
        dates = pd.to_datetime(["2025-01-31", "2025-02-28", "2025-03-31"])
        scope = {
            "pd": pd, "np": np, "pred": pd.DataFrame({"date": dates}),
            "portfolio_rc": pd.DataFrame({
                "date": dates[[0, 0, 2]], "ticker": ["A", "B", "A"],
                "pred_ret": [0.10, 0.01, 0.20], "vol_3m": [0.1, 0.1, 0.1],
                "risk_adj_score": [1.0, 0.1, 2.0], "fwd_ret_1m": [0.12, 0.04, 0.20],
            }),
        }
        for marker in ('from portfolio_weights import', 'signal_dates =', 'weights_wide = portfolio_rc'):
            source, = (
                "".join(cell["source"]) for cell in notebook["cells"]
                if cell["cell_type"] == "code" and marker in "".join(cell["source"])
            )
            exec(source, scope)
        result = scope["monthly_rc"]
        np.testing.assert_allclose(result["gross_ret"], [0.04, 0, 0.05])
        np.testing.assert_allclose(result["turnover"], [0.50, 0.50, 0.25])
        np.testing.assert_allclose(result["net_ret"], [0.039, -0.001, 0.0495])

    def test_rejects_bad_inputs(self):
        for scores in ([float("nan")], [float("inf")], [-1], [[1]]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                capped_weights(scores, 0.25)
        for cap in (0, -0.1, 1.01, float("nan")):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                capped_weights([1], cap)


if __name__ == "__main__":
    unittest.main()
