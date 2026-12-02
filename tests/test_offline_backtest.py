"""Timing and numerical regression tests for the maintained offline backtest."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from offline_backtest import FEATURES, metrics, modeling_panel, run, walk_forward


class OfflineBacktestTests(unittest.TestCase):
    def test_targets_follow_consecutive_month_end_prices(self):
        dates = pd.to_datetime(["2023-01-31", "2023-02-27", "2023-02-28", "2023-04-28"])
        bars = pd.DataFrame({"date": dates, "ticker": "A", "adj_close": [100, 105, 110, 150], "volume": 1000})
        result = modeling_panel(bars)
        self.assertEqual(result.date.tolist(), list(dates[[0, 2, 3]]))
        self.assertEqual(result.target_end.iloc[0], dates[2])
        self.assertAlmostEqual(result.target.iloc[0], 0.10)
        self.assertTrue(result.target.iloc[1:].isna().all())
        self.assertTrue(result.target_end.iloc[1:].isna().all())

    def test_missing_close_is_not_forward_filled(self):
        dates = pd.to_datetime(["2023-01-31", "2023-02-27", "2023-02-28"])
        bars = pd.DataFrame({
            "date": [*dates, dates[0], dates[2]], "ticker": ["A", "A", "A", "B", "B"],
            "adj_close": [100, 105, np.nan, 50, 60], "volume": 1000,
        })
        result = modeling_panel(bars)
        self.assertTrue(result.query("ticker == 'A'").target.isna().all())
        self.assertAlmostEqual(result.query("ticker == 'B'").target.iloc[0], 0.20)

    def test_same_close_label_never_enters_earlier_fit(self):
        dates = pd.date_range("2020-01-31", periods=5, freq="ME")
        panel = pd.DataFrame({
            "date": dates, "ticker": "A", "target": [.1, .2, .3, .4, np.nan],
            "target_end": [*dates[1:], pd.NaT],
            **{key: range(1, 6) if key == FEATURES[0] else [1] * 5 for key in FEATURES},
        })
        first = walk_forward(panel, train_months=3)
        panel.loc[panel.date.eq(dates[2]), "target"] = 0.8
        second = walk_forward(panel, train_months=3)
        self.assertEqual(first.date.iloc[0], dates[3])
        self.assertEqual(first.latest_training_label_end.iloc[0], dates[2])
        self.assertAlmostEqual(first.prediction.iloc[0], second.prediction.iloc[0])
        self.assertTrue((first.latest_training_label_end < first.date).all())

    def test_snapshot_regression(self):
        result = run(pd.read_csv(ROOT / "data/processed/prices_clean.csv"))
        self.assertEqual(len(result), 65)
        self.assertEqual(result.signal_date.iloc[0], pd.Timestamp("2020-07-31"))
        self.assertEqual(result.return_end_date.iloc[-1], pd.Timestamp("2025-12-31"))
        self.assertTrue((result.latest_training_label_end < result.signal_date).all())
        self.assertTrue((result.return_end_date.dt.to_period("M") == result.signal_date.dt.to_period("M") + 1).all())
        self.assertTrue(result.max_risk_weight.le(0.25).all())
        np.testing.assert_allclose(metrics(result).cagr, [0.047409, 0.017232, 0.139530], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
