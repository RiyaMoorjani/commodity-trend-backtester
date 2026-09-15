"""Technical and Volatility Indicators for Systematic Trading.

Pure mathematical functions with zero side effects.

Why ATR (Average True Range) Matters for a Trading Desk:
Standard charting tutorials only focus on price indicators (e.g. moving averages, RSI).
However, a professional commodity trading desk uses volatility measures like ATR for
two core risk management pillars:
1. Dynamic Position Sizing: Risking a fixed dollar amount per trade requires determining
   how much the contract moves on an average day. In high-volatility regimes (e.g. crop
   freeze, geopolitical crisis), ATR expands, automatically scaling down contract count.
   In low-volatility quiet regimes, ATR contracts, allowing larger positions for identical
   dollar risk.
2. Market-Adaptive Stop-Losses: A fixed percentage stop (e.g., 2% stop) fails across
   different commodities and volatility regimes. In volatile commodities like natural gas,
   a 2% stop is choked out by normal intraday noise; in sleepy interest rate products,
   2% represents months of standard deviation. An ATR-based trailing stop scales with the
   underlying asset's current volatility, giving the trend room to breathe while capping downside.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Calculate Simple Moving Average (SMA).

    Parameters
    ----------
    series : pd.Series
        Price series (e.g. Close prices).
    window : int
        Lookback window (number of periods).

    Returns
    -------
    pd.Series
        Rolling simple arithmetic mean of the series.
    """
    if window <= 0:
        raise ValueError(f"Window must be a positive integer, got {window}")
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Calculate Exponential Moving Average (EMA).

    Parameters
    ----------
    series : pd.Series
        Price series (e.g. Close prices).
    span : int
        Decay span (number of periods).

    Returns
    -------
    pd.Series
        Exponential moving average with alpha = 2 / (span + 1).
    """
    if span <= 0:
        raise ValueError(f"Span must be a positive integer, got {span}")
    return series.ewm(span=span, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """Calculate the True Range (TR) for each bar.

    TR_t = max(High_t - Low_t, |High_t - Close_{t-1}|, |Low_t - Close_{t-1}|)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'High', 'Low', and 'Close' columns.

    Returns
    -------
    pd.Series
        True range series.
    """
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # For the very first bar where prev_close is NaN, TR is simply High - Low
    tr.iloc[0] = high.iloc[0] - low.iloc[0]
    return tr


def average_true_range(
    df: pd.DataFrame,
    window: int = 14,
    smoothing: str = "wilder",
) -> pd.Series:
    """Calculate Average True Range (ATR) volatility.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'High', 'Low', and 'Close' columns.
    window : int, default 14
        ATR smoothing period.
    smoothing : str, default 'wilder'
        Smoothing method:
        - 'wilder': J. Welles Wilder's RMA (exponential moving average with alpha = 1 / window)
        - 'sma': Simple rolling average of True Range

    Returns
    -------
    pd.Series
        Smoothed Average True Range series.
    """
    if window <= 0:
        raise ValueError(f"Window must be a positive integer, got {window}")

    tr = true_range(df)

    if smoothing.lower() == "wilder":
        # Wilder's original exponential smoothing: alpha = 1 / window
        atr = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    elif smoothing.lower() == "sma":
        atr = tr.rolling(window=window, min_periods=window).mean()
    else:
        raise ValueError(f"Unknown smoothing method '{smoothing}'. Use 'wilder' or 'sma'.")

    return atr
