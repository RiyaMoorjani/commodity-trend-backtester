"""Strategy and Signal Generation Layer.

========================================================================================
STRATEGY THESIS: WHY TREND-FOLLOWING WORKS SPECIFICALLY IN COMMODITIES
========================================================================================
Unlike equities, which are claims on corporate cash flows subject to rapid sentiment
repricing, commodities are physical assets bounded by strict real-world supply and demand
constraints. Trends in commodities persist over multi-month horizons because physical
adjustments cannot happen instantaneously:
1. Supply Inelasticity: When an unexpected supply disruption occurs (e.g. mine flooding,
   frost damaging coffee/wheat crops, or refinery outages), new supply cannot be brought
   online by pressing a button. Mining extraction, crop planting-to-harvest cycles, and
   petroleum drilling require months or years of lead time and heavy capital expenditure.
2. Storage & Transportation Bottlenecks: Physical inventories can buffer shocks only
   temporarily. Once commercial storage draws down, pipeline and tanker shipping capacities
   create friction, forcing spot prices to climb steadily to ration demand.
3. Slow Commercial Hedging Adjustments: Industrial consumers (airlines, utilities) and
   producers (farmers, miners) adjust their hedging programs in staggered, bureaucratic
   intervals rather than rebalancing dynamically on day one.
Because supply and demand imbalances build up and resolve gradually through physical markets,
directional momentum persists, allowing systematic trend-following rules to capture
meaningful risk premiums.
========================================================================================

Lookahead Bias Prevention:
Signal generation must strictly lag market observations. When calculating a moving-average
crossover on day t using day t's closing price, the portfolio cannot trade at day t's close
or day t's open. The signal must be shifted forward by 1 trading day (`shift(1)`) so that
orders are executed on day t+1 using only information verified up to the close of day t.
"""

from __future__ import annotations

import pandas as pd
from src.indicators import ema, sma


def generate_signals(
    df: pd.DataFrame,
    fast_window: int = 20,
    slow_window: int = 50,
    ma_type: str = "sma",
) -> pd.DataFrame:
    """Generate dual moving-average crossover signals with strict 1-day lag.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'Close' column.
    fast_window : int, default 20
        Lookback period for fast moving average.
    slow_window : int, default 50
        Lookback period for slow moving average.
    ma_type : str, default 'sma'
        Type of moving average: 'sma' or 'ema'.

    Returns
    -------
    pd.DataFrame
        DataFrame with added columns:
        - 'fast_ma': Fast moving average series
        - 'slow_ma': Slow moving average series
        - 'raw_signal': Contemporaneous signal (1 for Long, 0 for Flat)
        - 'signal': Strictly 1-day lagged signal used for execution (eliminating lookahead bias)

    Raises
    ------
    ValueError
        If fast_window >= slow_window or fast_window <= 0.
    """
    if fast_window <= 0 or slow_window <= 0:
        raise ValueError(f"Windows must be positive, got fast={fast_window}, slow={slow_window}")
    if fast_window >= slow_window:
        raise ValueError(
            f"Fast window ({fast_window}) must be strictly smaller than slow window ({slow_window})"
        )
    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain a 'Close' column for signal generation.")

    out = df.copy()

    # 1. Compute moving averages
    if ma_type.lower() == "sma":
        out["fast_ma"] = sma(out["Close"], fast_window)
        out["slow_ma"] = sma(out["Close"], slow_window)
    elif ma_type.lower() == "ema":
        out["fast_ma"] = ema(out["Close"], fast_window)
        out["slow_ma"] = ema(out["Close"], slow_window)
    else:
        raise ValueError(f"Unknown ma_type '{ma_type}'. Choose 'sma' or 'ema'.")

    # 2. Raw contemporaneous crossover signal: 1 = Long, 0 = Flat
    # When fast MA > slow MA, condition is bullish.
    raw_signal = (out["fast_ma"] > out["slow_ma"]).astype(int)

    # During initial warmup period where MAs are NaN, force signal to 0
    raw_signal = raw_signal.where(out["slow_ma"].notna(), 0)
    out["raw_signal"] = raw_signal

    # 3. CRITICAL: 1-day lag to eliminate lookahead bias
    # Signal decided at close of day t is only eligible for trading at day t+1
    out["signal"] = out["raw_signal"].shift(1).fillna(0).astype(int)

    return out
