"""Timing and numerical regression tests for the maintained offline backtest."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from offline_backtest import FEATURES, metrics, modeling_panel, read_price_snapshot, run, validated_bars, walk_forward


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

    def test_empty_month_end_placeholder_does_not_erase_returns(self):
        dates = pd.to_datetime(["2025-12-31", "2026-01-30", "2026-02-27"])
        bars = pd.DataFrame({
            "date": dates, "ticker": "A", "adj_close": [100, 110, 121], "volume": 1000,
        })
        placeholder = pd.DataFrame({
            "date": [pd.Timestamp("2026-01-31")], "ticker": ["A"],
            "adj_close": [np.nan], "volume": [np.nan],
        })
        result = modeling_panel(pd.concat([bars, placeholder], ignore_index=True))
        self.assertEqual(result.date.tolist(), list(dates))
        np.testing.assert_allclose(result.target.iloc[:2], [.1, .1])
        self.assertEqual(result.target_end.iloc[:2].tolist(), list(dates[1:]))
        pd.testing.assert_frame_equal(result, modeling_panel(bars))

    def test_empty_csv_dates_do_not_change_session_features_or_volume(self):
        dates = pd.bdate_range("2025-01-01", "2025-11-28")
        bars = pd.DataFrame({
            "date": [*dates, *dates], "ticker": ["A"] * len(dates) + ["B"] * len(dates),
            "adj_close": np.r_[100 + np.arange(len(dates)), 70 + 2 * np.arange(len(dates))],
            "volume": np.r_[1000 + np.arange(len(dates)), 2000 + 3 * np.arange(len(dates))],
        })
        # Empty Saturday and Sunday, one inside a month and one at its end.
        blank_dates = pd.to_datetime(["2025-06-14", "2025-11-30"])
        placeholders = pd.DataFrame({
            "date": [*blank_dates, *blank_dates], "ticker": ["A", "A", "B", "B"],
            "adj_close": np.nan, "volume": np.nan,
        })
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prices.csv"
            pd.concat([bars, placeholders], ignore_index=True).to_csv(path, index=False)
            result = modeling_panel(read_price_snapshot(path))
        expected = modeling_panel(bars)
        self.assertTrue(expected[FEATURES].notna().all(axis=1).any())
        pd.testing.assert_frame_equal(result, expected)

    def test_all_empty_month_does_not_bridge_nonconsecutive_months(self):
        bars = pd.DataFrame({
            "date": ["2025-01-31", "2025-02-28", "2025-03-31", "2025-04-30"],
            "ticker": "A", "adj_close": [100, np.nan, 120, 132],
            "volume": [1000, np.nan, 1000, 1000],
        })
        result = modeling_panel(bars)
        self.assertEqual(result.date.tolist(), list(pd.to_datetime(
            ["2025-01-31", "2025-03-31", "2025-04-30"]
        )))
        self.assertTrue(pd.isna(result.target.iloc[0]))
        self.assertTrue(pd.isna(result.target_end.iloc[0]))
        self.assertAlmostEqual(result.target.iloc[1], .1)

    def test_empty_grid_has_clear_validation_error(self):
        bars = pd.DataFrame({
            "date": ["2025-12-31"], "ticker": ["A"],
            "adj_close": [np.nan], "volume": [np.nan],
        })
        for data in (bars, bars.iloc[:0]):
            with self.subTest(rows=len(data)):
                with self.assertRaisesRegex(ValueError, "No observed adjusted closes"):
                    modeling_panel(data)

    def test_bad_supplied_value_on_blank_date_is_not_discarded(self):
        bars = pd.DataFrame({
            "date": ["2026-01-30", "2026-01-31"], "ticker": ["A", "A"],
            "adj_close": [110, np.nan], "volume": [1000, -1],
        })
        with self.assertRaisesRegex(ValueError, "Invalid volume for A on 2026-01-31"):
            modeling_panel(bars)

    def test_missing_close_is_not_forward_filled(self):
        dates = pd.to_datetime(["2023-01-31", "2023-02-27", "2023-02-28"])
        bars = pd.DataFrame({
            "date": [*dates, dates[0], dates[2]], "ticker": ["A", "A", "A", "B", "B"],
            "adj_close": [100, 105, np.nan, 50, 60], "volume": 1000,
        })
        result = modeling_panel(bars)
        self.assertTrue(result.query("ticker == 'A'").target.isna().all())
        self.assertAlmostEqual(result.query("ticker == 'B'").target.iloc[0], 0.20)

    def test_rejects_invalid_supplied_bar_values(self):
        base = {"date": ["2025-12-31"], "ticker": ["ZS"], "adj_close": [225.0], "volume": [1000]}
        cases = {
            "adj_close": [-1, 0, np.inf, "invalid", True],
            "volume": [-1, -np.inf, "invalid", False],
        }
        for column, values in cases.items():
            for value in values:
                with self.subTest(column=column, value=value):
                    bars = pd.DataFrame(base | {column: [value]})
                    with self.assertRaisesRegex(
                        ValueError, rf"Invalid {column} for ZS on 2025-12-31"
                    ):
                        modeling_panel(bars)

    def test_missing_observations_and_zero_volume_are_valid(self):
        bars = pd.DataFrame({
            "date": ["2025-11-28", "2025-12-31"], "ticker": ["ZS", "ZS"],
            "adj_close": ["225.0", None], "volume": [0.0, np.nan],
        })
        cleaned = validated_bars(bars)
        self.assertEqual(cleaned.adj_close.iloc[0], 225.0)
        self.assertTrue(pd.isna(cleaned.adj_close.iloc[1]))
        self.assertEqual(cleaned.volume.iloc[0], 0.0)
        self.assertTrue(pd.isna(cleaned.volume.iloc[1]))
        self.assertTrue(modeling_panel(bars).target.isna().all())

    def test_reports_missing_required_column(self):
        with self.assertRaisesRegex(ValueError, "Missing price columns: volume"):
            modeling_panel(pd.DataFrame(columns=["date", "ticker", "adj_close"]))

    def test_cli_preserves_reports_on_an_invalid_price(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            prices = folder / "prices.csv"
            prices.write_text("date,ticker,adj_close,volume\n2025-12-31,ZS,-1,1000\n")
            output = folder / "report"
            output.mkdir()
            for name in ("monthly_returns.csv", "performance_summary.csv"):
                (output / name).write_bytes(b"previous report\n")
            result = subprocess.run(
                [sys.executable, str(ROOT / "notebooks/offline_backtest.py"),
                 "--prices", str(prices), "--output-dir", str(output)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Invalid adj_close for ZS on 2025-12-31", result.stderr)
            self.assertEqual(
                {file.name: file.read_bytes() for file in output.iterdir()},
                {"monthly_returns.csv": b"previous report\n",
                 "performance_summary.csv": b"previous report\n"},
            )

    def test_csv_recognizes_empty_placeholder_bars_and_missing_volume(self):
        with tempfile.TemporaryDirectory() as temp:
            prices = Path(temp) / "prices.csv"
            prices.write_text(
                "date,ticker,open,close,adj_close,volume\n"
                "2025-11-27,ZS,,,,\n"
                "2025-11-28,ZS,223,225,225,\n"
                "2025-12-31,ZS,225,230,230,0\n"
            )
            bars = read_price_snapshot(prices)
            self.assertTrue(pd.isna(bars.adj_close.iloc[0]))
            self.assertTrue(pd.isna(bars.volume.iloc[0]))
            self.assertEqual(bars.adj_close.iloc[1], 225.0)
            self.assertTrue(pd.isna(bars.volume.iloc[1]))
            self.assertEqual(bars.volume.iloc[2], 0.0)

    def test_csv_rejects_hidden_na_tokens_and_partially_missing_bars(self):
        cases = (
            ("NaN", "1000", "", "adj_close"),
            ("NULL", "1000", "", "adj_close"),
            ("N/A", "1000", "", "adj_close"),
            ("", "1000", "", "adj_close"),
            ("", "", "225", "adj_close"),
            ("225", "NaN", "", "volume"),
            ("225", "NULL", "", "volume"),
            ("225", "N/A", "", "volume"),
        )
        with tempfile.TemporaryDirectory() as temp:
            prices = Path(temp) / "prices.csv"
            for adj_close, volume, close, field in cases:
                with self.subTest(adj_close=adj_close, volume=volume, close=close):
                    prices.write_text(
                        "date,ticker,close,adj_close,volume\n"
                        f"2025-12-31,ZS,{close},{adj_close},{volume}\n"
                    )
                    with self.assertRaisesRegex(
                        ValueError, rf"Invalid {field} for ZS on 2025-12-31"
                    ):
                        read_price_snapshot(prices)

    def test_csv_does_not_relax_date_or_ticker_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            prices = Path(temp) / "prices.csv"
            for row in ("2025-12-31,NA,225,1000", ",ZS,225,1000"):
                with self.subTest(row=row):
                    prices.write_text("date,ticker,adj_close,volume\n" + row + "\n")
                    with self.assertRaisesRegex(ValueError, "Dates and tickers must be non-null"):
                        read_price_snapshot(prices)

    def test_cli_rejects_hidden_na_tokens_before_replacing_existing_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            prices = folder / "prices.csv"
            output = folder / "report"
            output.mkdir()
            before = {"monthly_returns.csv": b"previous monthly report\n",
                      "performance_summary.csv": b"previous summary\n"}
            for name, content in before.items():
                (output / name).write_bytes(content)
            original_mtimes = {file.name: file.stat().st_mtime_ns for file in output.iterdir()}
            for token in ("", "NaN", "NULL", "N/A"):
                with self.subTest(token=token):
                    prices.write_text(
                        "date,ticker,adj_close,volume\n"
                        f"2025-12-31,ZS,{token},993700\n"
                    )
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "notebooks/offline_backtest.py"),
                         "--prices", str(prices), "--output-dir", str(output)],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Invalid adj_close for ZS on 2025-12-31", result.stderr)
                    self.assertEqual({file.name: file.read_bytes() for file in output.iterdir()}, before)
                    self.assertEqual({file.name: file.stat().st_mtime_ns for file in output.iterdir()},
                                     original_mtimes)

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

    def test_full_snapshot_ignores_added_empty_month_end(self):
        bars = read_price_snapshot(ROOT / "data/processed/prices_clean.csv")
        date = pd.Timestamp("2025-11-30")
        self.assertFalse(bars.date.eq(date).any())
        tickers = bars.ticker.unique()
        placeholders = pd.DataFrame({
            "date": date, "ticker": tickers,
            "adj_close": np.nan, "volume": np.nan,
        })
        expected = run(bars)
        result = run(pd.concat([bars, placeholders], ignore_index=True))
        self.assertEqual(len(result), 65)
        pd.testing.assert_frame_equal(result, expected)

    def test_snapshot_regression(self):
        result = run(read_price_snapshot(ROOT / "data/processed/prices_clean.csv"))
        self.assertEqual(len(result), 65)
        self.assertEqual(result.signal_date.iloc[0], pd.Timestamp("2020-07-31"))
        self.assertEqual(result.return_end_date.iloc[-1], pd.Timestamp("2025-12-31"))
        self.assertTrue((result.latest_training_label_end < result.signal_date).all())
        self.assertTrue((result.return_end_date.dt.to_period("M") == result.signal_date.dt.to_period("M") + 1).all())
        self.assertTrue(result.max_risk_weight.le(0.25).all())
        np.testing.assert_allclose(metrics(result).cagr, [0.047409, 0.017232, 0.139530], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
