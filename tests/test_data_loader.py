"""Unit tests for data loader and validator."""

import io
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.data_loader import load_and_validate_data


class TestDataLoader(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_valid_data(self):
        csv_data = """Date,Open,High,Low,Close,Volume
2023-01-03,50.0,52.0,49.5,51.0,10000
2023-01-04,51.0,53.0,50.0,52.5,12000
2023-01-05,52.5,54.0,51.5,53.0,11000
"""
        file_path = self.temp_path / "valid.csv"
        file_path.write_text(csv_data)

        df = load_and_validate_data(file_path)
        self.assertEqual(len(df), 3)
        self.assertTrue(isinstance(df.index, pd.DatetimeIndex))
        self.assertTrue(df.index.is_monotonic_increasing)
        self.assertEqual(list(df.columns), ["Open", "High", "Low", "Close", "Volume"])

    def test_reject_high_less_than_low(self):
        csv_data = """Date,Open,High,Low,Close,Volume
2023-01-03,50.0,52.0,49.5,51.0,10000
2023-01-04,51.0,48.0,52.0,50.0,12000
2023-01-05,52.5,54.0,51.5,53.0,11000
"""
        file_path = self.temp_path / "corrupt_hl.csv"
        file_path.write_text(csv_data)

        # With drop_invalid=True, row 2023-01-04 should be dropped
        df = load_and_validate_data(file_path, drop_invalid=True)
        self.assertEqual(len(df), 2)
        self.assertNotIn(pd.Timestamp("2023-01-04"), df.index)

        # With drop_invalid=False, should raise ValueError
        with self.assertRaises(ValueError):
            load_and_validate_data(file_path, drop_invalid=False)

    def test_reject_missing_close(self):
        csv_data = """Date,Open,High,Low,Close,Volume
2023-01-03,50.0,52.0,49.5,51.0,10000
2023-01-04,51.0,53.0,50.0,,12000
2023-01-05,52.5,54.0,51.5,53.0,11000
"""
        file_path = self.temp_path / "missing_close.csv"
        file_path.write_text(csv_data)

        df = load_and_validate_data(file_path, drop_invalid=True)
        self.assertEqual(len(df), 2)
        self.assertNotIn(pd.Timestamp("2023-01-04"), df.index)

    def test_chronological_sorting(self):
        csv_data = """Date,Open,High,Low,Close,Volume
2023-01-05,52.5,54.0,51.5,53.0,11000
2023-01-03,50.0,52.0,49.5,51.0,10000
2023-01-04,51.0,53.0,50.0,52.5,12000
"""
        file_path = self.temp_path / "unsorted.csv"
        file_path.write_text(csv_data)

        df = load_and_validate_data(file_path)
        self.assertEqual(df.index[0], pd.Timestamp("2023-01-03"))
        self.assertEqual(df.index[-1], pd.Timestamp("2023-01-05"))
        self.assertTrue(df.index.is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
