"""Unit tests for indicators module."""

import unittest
import numpy as np
import pandas as pd
from src.indicators import average_true_range, ema, sma, true_range


class TestIndicators(unittest.TestCase):
    def test_sma_values(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = sma(s, window=3)

        self.assertTrue(np.isnan(result.iloc[0]))
        self.assertTrue(np.isnan(result.iloc[1]))
        self.assertAlmostEqual(result.iloc[2], 20.0)
        self.assertAlmostEqual(result.iloc[3], 30.0)
        self.assertAlmostEqual(result.iloc[4], 40.0)

    def test_sma_invalid_window(self):
        s = pd.Series([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            sma(s, window=0)

    def test_ema_values(self):
        s = pd.Series([10.0, 10.0, 10.0, 10.0])
        result = ema(s, span=3)
        # Constant series EMA should equal constant
        for val in result:
            self.assertAlmostEqual(val, 10.0)

    def test_true_range_gaps(self):
        # Case 1: Normal bar (no gap)
        # Bar 0: H=105, L=95, C=100
        # Bar 1: H=110, L=98, C=105 -> TR = max(110-98, |110-100|, |98-100|) = max(12, 10, 2) = 12
        # Bar 2: Gap Up: H=130, L=120, C=125 -> TR = max(130-120, |130-105|, |120-105|) = max(10, 25, 15) = 25
        # Bar 3: Gap Down: H=115, L=100, C=105 -> TR = max(115-100, |115-125|, |100-125|) = max(15, 10, 25) = 25
        df = pd.DataFrame({
            "High": [105.0, 110.0, 130.0, 115.0],
            "Low": [95.0, 98.0, 120.0, 100.0],
            "Close": [100.0, 105.0, 125.0, 105.0],
        })

        tr = true_range(df)
        self.assertAlmostEqual(tr.iloc[0], 10.0)  # 105 - 95
        self.assertAlmostEqual(tr.iloc[1], 12.0)
        self.assertAlmostEqual(tr.iloc[2], 25.0)
        self.assertAlmostEqual(tr.iloc[3], 25.0)

    def test_average_true_range_output(self):
        dates = pd.date_range("2023-01-01", periods=30, freq="B")
        df = pd.DataFrame(
            {
                "High": [55.0] * 30,
                "Low": [45.0] * 30,
                "Close": [50.0] * 30,
            },
            index=dates,
        )

        atr_wilder = average_true_range(df, window=14, smoothing="wilder")
        atr_sma = average_true_range(df, window=14, smoothing="sma")

        # Constant 10 pt range -> ATR should converge to 10.0
        self.assertAlmostEqual(atr_wilder.iloc[-1], 10.0, places=4)
        self.assertAlmostEqual(atr_sma.iloc[-1], 10.0, places=4)


if __name__ == "__main__":
    unittest.main()
