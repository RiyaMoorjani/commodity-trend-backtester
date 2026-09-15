"""Download real historical commodity futures price data using yfinance.

Downloads daily continuous contract data for core physical commodity benchmarks:
- CL=F : Light Sweet Crude Oil Futures (NYMEX)
- GC=F : Gold Futures (COMEX)
- HG=F : Copper Futures (COMEX)
- ZC=F : Corn Futures (CBOT)

Saves clean OHLCV CSVs directly to data/ directory ready for ingestion by data_loader.py.
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

COMMODITY_TICKERS = {
    "crude_oil_real.csv": ("CL=F", "WTI Crude Oil Futures"),
    "gold_real.csv": ("GC=F", "Gold Futures"),
    "copper_real.csv": ("HG=F", "Copper Futures"),
    "corn_real.csv": ("ZC=F", "Corn Futures"),
}


def download_commodity_data(
    start_date: str = "2019-01-01",
    end_date: str = "2024-06-01",
    output_dir: Path = Path("data"),
) -> dict[str, Path]:
    """Download daily commodity futures data and export to clean CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded_files = {}

    for filename, (ticker, label) in COMMODITY_TICKERS.items():
        logger.info(f"Fetching {label} ({ticker}) from {start_date} to {end_date}...")
        try:
            raw = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if raw.empty:
                logger.warning(f"No data returned for {ticker}.")
                continue

            # Flatten multi-index columns if present (yfinance >= 0.2.40)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [c[0] for c in raw.columns]

            raw = raw.reset_index()

            # Ensure required OHLCV column names
            col_map = {
                "Date": "Date",
                "Open": "Open",
                "High": "High",
                "Low": "Low",
                "Close": "Close",
                "Volume": "Volume",
            }

            # Select and rename available columns
            available_cols = [c for c in col_map.keys() if c in raw.columns]
            df = raw[available_cols].copy()

            # Fill missing volumes with 0 if absent
            if "Volume" not in df.columns:
                df["Volume"] = 1000

            # Drop any entirely empty rows
            df = df.dropna(subset=["Close", "High", "Low", "Open"])

            dest_path = output_dir / filename
            df.to_csv(dest_path, index=False)
            logger.info(f"Successfully saved {len(df)} bars for {label} to: {dest_path}")
            downloaded_files[ticker] = dest_path

        except Exception as e:
            logger.error(f"Failed downloading {ticker}: {e}")

    return downloaded_files


if __name__ == "__main__":
    download_commodity_data()
