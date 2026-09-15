"""Unit tests for performance metrics module."""

import unittest
import numpy as np
import pandas as pd
from src.metrics import calculate_metrics, format_metrics_table


class TestMetrics(unittest.TestCase):
    def test_total_return_and_max_drawdown(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="B")
        # 100 -> 120 (Peak) -> 90 (Drawdown: (90 - 120)/120 = -25%) -> 105 -> 150
        eq_series = pd.Series([100.0, 120.0, 90.0, 105.0, 150.0], index=dates)
        eq_df = pd.DataFrame({
            "Equity": eq_series,
            "Daily_Return": eq_series.pct_change().fillna(0.0),
        })

        metrics = calculate_metrics(eq_df)
        self.assertAlmostEqual(metrics["Total Return (%)"], 50.0)  # (150 - 100) / 100 = 50%
        self.assertAlmostEqual(metrics["Max Drawdown (%)"], -25.0)

    def test_trade_log_asymmetry_metrics(self):
        """Verify Profit Factor and Payoff Ratio correctly capture asymmetry with sub-50% win rate."""
        dates = pd.date_range("2023-01-01", periods=10, freq="B")
        eq_df = pd.DataFrame({
            "Equity": [100_000.0] * 10,
            "Daily_Return": [0.0] * 10,
        }, index=dates)

        # 5 trades: 2 wins (+$600, +$400), 3 losses (-$100, -$100, -$100)
        # Win rate = 2 / 5 = 40.0%
        # Gross profit = 1,000, Gross loss = 300 -> Profit Factor = 3.33
        # Avg win = 500, Avg loss = 100 -> Payoff Ratio = 5.0
        trade_log = pd.DataFrame({
            "PnL": [600.0, -100.0, 400.0, -100.0, -100.0],
        })

        metrics = calculate_metrics(eq_df, trade_log=trade_log)

        self.assertEqual(metrics["Total Trades"], 5)
        self.assertEqual(metrics["Winning Trades"], 2)
        self.assertEqual(metrics["Losing Trades"], 3)
        self.assertAlmostEqual(metrics["Win Rate (%)"], 40.0)
        self.assertAlmostEqual(metrics["Profit Factor"], 1000.0 / 300.0, places=2)
        self.assertAlmostEqual(metrics["Average Win ($)"], 500.0)
        self.assertAlmostEqual(metrics["Average Loss ($)"], 100.0)
        self.assertAlmostEqual(metrics["Payoff Ratio (Avg Win / Avg Loss)"], 5.0)

    def test_format_metrics_table(self):
        strat_m = {"Initial Capital ($)": 100000, "Total Return (%)": 25.5, "Sharpe Ratio": 1.25}
        bench_m = {"Initial Capital ($)": 100000, "Total Return (%)": 10.0, "Sharpe Ratio": 0.55}
        table = format_metrics_table(strat_m, bench_m)
        self.assertIn("Strategy (Trend)", table)
        self.assertIn("Benchmark (Buy & Hold)", table)
        self.assertIn("25.50%", table)


if __name__ == "__main__":
    unittest.main()
