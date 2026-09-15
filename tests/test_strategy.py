"""Unit tests for strategy and signal generation."""

import unittest
import pandas as pd
from src.strategy import generate_signals


class TestStrategy(unittest.TestCase):
    def test_window_validation(self):
        df = pd.DataFrame({"Close": [10, 11, 12]})
        # Fast >= Slow should raise error
        with self.assertRaises(ValueError):
            generate_signals(df, fast_window=50, slow_window=20)
        with self.assertRaises(ValueError):
            generate_signals(df, fast_window=20, slow_window=20)

    def test_strict_one_day_shift_prevents_lookahead(self):
        """Verify that raw crossover at day t does NOT produce actionable signal until day t+1."""
        # Create a series that starts low, then jumps high to create a fast > slow crossover
        prices = [10.0] * 10 + [50.0] * 10
        df = pd.DataFrame({
            "Close": prices,
            "Date": pd.date_range("2023-01-01", periods=20, freq="B"),
        }).set_index("Date")

        res = generate_signals(df, fast_window=3, slow_window=5, ma_type="sma")

        # Find the first index where fast_ma crossed above slow_ma
        crossover_idx = None
        for i in range(len(res)):
            if res["raw_signal"].iloc[i] == 1:
                crossover_idx = i
                break

        self.assertIsNotNone(crossover_idx, "Should have experienced a crossover.")
        self.assertGreater(crossover_idx, 0)

        # On the exact day of crossover (crossover_idx):
        # raw_signal is 1, but actionable signal MUST BE 0 (no lookahead!)
        self.assertEqual(
            res["raw_signal"].iloc[crossover_idx],
            1,
            "Raw signal should detect crossover contemporaneously.",
        )
        self.assertEqual(
            res["signal"].iloc[crossover_idx],
            0,
            "Actionable signal on day t MUST be 0 to prevent lookahead bias!",
        )

        # On the NEXT trading day (crossover_idx + 1):
        # signal should now be 1
        self.assertEqual(
            res["signal"].iloc[crossover_idx + 1],
            1,
            "Actionable signal on day t+1 should now reflect the day t crossover.",
        )


if __name__ == "__main__":
    unittest.main()
