"""Unit tests for backtester execution engine."""

import unittest
import numpy as np
import pandas as pd
from src.backtester import buy_and_hold_benchmark, run_backtest


class TestBacktester(unittest.TestCase):
    def _create_synthetic_df(self, prices, atr_value=2.0, signal_values=None):
        n = len(prices)
        dates = pd.date_range("2023-01-01", periods=n, freq="B")
        if signal_values is None:
            signal_values = [1] * n

        df = pd.DataFrame(
            {
                "Open": prices,
                "High": [p + 1.0 for p in prices],
                "Low": [p - 1.0 for p in prices],
                "Close": prices,
                "signal": signal_values,
                "ATR": [atr_value] * n,
            },
            index=dates,
        )
        return df

    def test_volatility_position_sizing_inversely_scales_with_atr(self):
        """Test that doubling ATR cuts position size in half for identical dollar risk."""
        # Scenario A: ATR = 2.0
        df_low_vol = self._create_synthetic_df([100.0, 100.0, 100.0], atr_value=2.0, signal_values=[0, 1, 1])
        res_a = run_backtest(
            df_low_vol,
            initial_capital=100_000.0,
            risk_pct=0.01,
            atr_stop_mult=2.0,
            cost_bps=0.0,
        )
        # Expected dollar risk = $1,000. Stop distance = 2.0 * 2.0 = $4.0. Expected size = 1,000 / 4 = 250 units
        trade_a = res_a.trades[0] if res_a.trades else None
        pos_a = res_a.equity_curve["Position"].iloc[1]

        # Scenario B: ATR = 4.0 (double the volatility)
        df_high_vol = self._create_synthetic_df([100.0, 100.0, 100.0], atr_value=4.0, signal_values=[0, 1, 1])
        res_b = run_backtest(
            df_high_vol,
            initial_capital=100_000.0,
            risk_pct=0.01,
            atr_stop_mult=2.0,
            cost_bps=0.0,
        )
        # Expected dollar risk = $1,000. Stop distance = 2.0 * 4.0 = $8.0. Expected size = 1,000 / 8 = 125 units
        pos_b = res_b.equity_curve["Position"].iloc[1]

        self.assertAlmostEqual(pos_a, 250.0, places=1)
        self.assertAlmostEqual(pos_b, 125.0, places=1)
        self.assertAlmostEqual(pos_a / pos_b, 2.0, places=2, msg="Doubling ATR must halve position size.")

    def test_trailing_stop_trigger_and_risk_priority(self):
        """Verify trailing stop cuts the position when Low drops below stop level."""
        # Day 0: flat
        # Day 1: signal=1, enters at 100. Stop distance = 2 * 2.0 = 4.0. Initial stop = 96.0
        # Day 2: price rises to 110, High=111. Trailing stop ratchets to 111 - 4 = 107.0
        # Day 3: sudden flash crash: Open=105, Low=90, Close=95.
        # Low (90) drops below stop (107). Must trigger exit at Open (105).
        dates = pd.date_range("2023-01-01", periods=4, freq="B")
        df = pd.DataFrame(
            {
                "Open": [100.0, 100.0, 108.0, 105.0],
                "High": [101.0, 102.0, 111.0, 106.0],
                "Low": [99.0, 98.0, 107.0, 90.0],
                "Close": [100.0, 101.0, 110.0, 95.0],
                "signal": [0, 1, 1, 1],  # Signal remains bullish, but stop MUST override it
                "ATR": [2.0, 2.0, 2.0, 2.0],
            },
            index=dates,
        )

        res = run_backtest(df, initial_capital=100_000.0, atr_stop_mult=2.0, cost_bps=0.0)

        self.assertEqual(len(res.trades), 1, "Should have executed 1 completed trade.")
        trade = res.trades[0]
        self.assertEqual(trade.exit_reason, "Stop-Loss", "Exit must be Stop-Loss, overriding bullish signal.")
        self.assertAlmostEqual(trade.exit_price, 105.0)  # Open was 105, below the 107 stop

    def test_transaction_costs_deducted(self):
        """Verify transaction costs reduce cash balance on round-trip trade."""
        df = self._create_synthetic_df([100.0, 100.0, 100.0, 100.0], atr_value=2.0, signal_values=[0, 1, 1, 0])
        # Flat price throughout: zero price PnL, only cost friction
        res = run_backtest(df, initial_capital=100_000.0, cost_bps=10.0)  # 10 bps

        self.assertGreater(res.total_costs, 0.0)
        self.assertLess(res.final_equity, 100_000.0)
        self.assertAlmostEqual(res.final_equity, 100_000.0 - res.total_costs, places=1)

    def test_buy_and_hold_benchmark(self):
        df = self._create_synthetic_df([100.0, 110.0, 120.0], atr_value=2.0)
        bm = buy_and_hold_benchmark(df, initial_capital=100_000.0, cost_bps=0.0)
        self.assertEqual(len(bm), 3)
        self.assertAlmostEqual(bm["Equity"].iloc[0], 100_000.0)
        self.assertAlmostEqual(bm["Equity"].iloc[-1], 120_000.0)


if __name__ == "__main__":
    unittest.main()
