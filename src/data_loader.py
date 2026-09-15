"""Data Loader and Validator for Systematic Trading Systems.

Why this matters for a Market Analyst:
A quantitative or market research analyst's first duty is never trusting an incoming
dataset blindly. Vendor data, exchange feeds, and historical scrapers frequently contain
bad ticks, inverted prices (High < Low), zero/negative prints, duplicated dates, or missing
closes due to holiday schedules and contract roll anomalies. Validating before modeling is
a critical hallmark of professional rigor that prevents garbage-in, garbage-out backtesting.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def load_and_validate_data(
    filepath: Union[str, Path],
    drop_invalid: bool = True,
) -> pd.DataFrame:
    """Load OHLCV price series from CSV, enforce chronological ordering, and validate integrity.

    Parameters
    ----------
    filepath : str | Path
        Path to the CSV file.
    drop_invalid : bool, default True
        If True, drops corrupt rows and logs a warning.
        If False, raises a ValueError upon encountering invalid data.

    Returns
    -------
    pd.DataFrame
        Cleaned, validated OHLCV DataFrame indexed by DateTime in strictly ascending order.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required columns are missing, dataset is empty, or invalid data cannot be reconciled.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found at: {path.resolve()}")

    # 1. Read CSV
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Data file is empty: {path.resolve()}")

    # 2. Normalize column names (case-insensitive mapping to standard TitleCase)
    col_map = {col: col.strip().title() for col in df.columns}
    df = df.rename(columns=col_map)

    # Check for required OHLCV columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLCV columns: {missing_cols}. Found: {list(df.columns)}")

    initial_row_count = len(df)

    # 3. Parse dates & sort chronologically
    try:
        df["Date"] = pd.to_datetime(df["Date"])
    except Exception as e:
        raise ValueError(f"Failed to parse 'Date' column into datetime: {e}") from e

    # Drop duplicate dates, keeping the first occurrence
    dup_count = df.duplicated(subset=["Date"]).sum()
    if dup_count > 0:
        logger.warning(f"Detected {dup_count} duplicate date entries. Keeping first occurrence.")
        df = df.drop_duplicates(subset=["Date"], keep="first")

    # Sort chronologically ascending
    df = df.sort_values(by="Date").reset_index(drop=True)

    # Coerce numerical columns
    num_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Data integrity validations
    # Check A: Missing / NaN Close prices
    missing_close_mask = df["Close"].isna()

    # Check B: High < Low (fundamental price invalidity)
    high_lt_low_mask = df["High"] < df["Low"]

    # Check C: High must be >= Open and >= Close
    high_invalid_mask = (df["High"] < df["Open"]) | (df["High"] < df["Close"])

    # Check D: Low must be <= Open and <= Close
    low_invalid_mask = (df["Low"] > df["Open"]) | (df["Low"] > df["Close"])

    # Check E: Prices must be strictly positive (> 0)
    non_positive_price_mask = (
        (df["Open"] <= 0) | (df["High"] <= 0) | (df["Low"] <= 0) | (df["Close"] <= 0)
    )

    # Check F: Volume must be non-negative (>= 0)
    invalid_volume_mask = df["Volume"].isna() | (df["Volume"] < 0)

    # Aggregate invalid condition mask
    invalid_mask = (
        missing_close_mask
        | high_lt_low_mask
        | high_invalid_mask
        | low_invalid_mask
        | non_positive_price_mask
        | invalid_volume_mask
    )

    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        rejection_details = (
            f"Invalid rows detected: {invalid_count} / {len(df)} total rows.\n"
            f"  - Missing Close: {int(missing_close_mask.sum())}\n"
            f"  - High < Low: {int(high_lt_low_mask.sum())}\n"
            f"  - High < Open or Close: {int(high_invalid_mask.sum())}\n"
            f"  - Low > Open or Close: {int(low_invalid_mask.sum())}\n"
            f"  - Non-positive prices: {int(non_positive_price_mask.sum())}\n"
            f"  - Invalid/Negative volume: {int(invalid_volume_mask.sum())}"
        )

        if drop_invalid:
            logger.warning(f"Data Cleaning:\n{rejection_details}\nDropping invalid rows.")
            df = df[~invalid_mask].copy()
        else:
            raise ValueError(f"Data validation failed:\n{rejection_details}")

    if df.empty:
        raise ValueError("Data validation resulted in an empty DataFrame. No valid rows remaining.")

    # 5. Set Date as index
    df = df.set_index("Date").sort_index()

    logger.info(
        f"Data validation successful: {len(df)} valid trading days loaded "
        f"(dropped {initial_row_count - len(df)} rows from original {initial_row_count})."
    )
    return df
