"""Synthetic Commodity Price Series Generator with Regime Switching.

DISCLAIMER / NOTICE:
====================
THIS DATA IS STRICTLY SYNTHETIC AND ARTIFICIALLY GENERATED FOR CODE DEMONSTRATION,
TESTING, AND METHODOLOGICAL VALIDATION ONLY.
IT DOES NOT REPRESENT REAL HISTORICAL MARKET PRICES, EXCHANGE TRADES, OR A LIVE TRACK RECORD.
NEVER PRESENT SYNTHETIC BACKTEST RESULTS AS A REAL HISTORICAL PERFORMANCE TRACK RECORD.

Before presenting to an investment committee or trading desk, replace this sample data
with real historical futures prices (see README.md for instructions on Yahoo Finance,
CME DataMine, or Bloomberg exports).
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_synthetic_commodity_data(
    start_date: str = "2020-01-01",
    n_days: int = 1260,  # ~5 trading years
    initial_price: float = 70.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a regime-switching synthetic commodity price series.

    Simulates realistic commodity futures characteristics:
    - Trend regimes (persistent supply/demand imbalance drift)
    - Choppy / range-bound regimes (mean-reverting sideways chop)
    - Volatility clustering (periods of elevated GARCH-style shocks)

    Parameters
    ----------
    start_date : str, default "2020-01-01"
        Start date for trading calendar.
    n_days : int, default 1260
        Number of trading days to simulate (~5 years @ 252 days/yr).
    initial_price : float, default 70.0
        Starting price (e.g., $70/bbl crude oil or $70/cwt agricultural benchmark).
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        Guaranteed to satisfy High >= max(Open, Close) and Low <= min(Open, Close).
    """
    rng = np.random.default_rng(seed)

    # Business day calendar
    dates = pd.date_range(start=start_date, periods=n_days, freq="B")

    # Define 4 distinct market regimes:
    # 0: Choppy / Sideways: drift = 0.0000, vol = 0.010
    # 1: Bull Trend:        drift = +0.0012, vol = 0.012
    # 2: Bear Trend:        drift = -0.0010, vol = 0.015
    # 3: Volatility Shock:  drift = -0.0002, vol = 0.028 (elevated panic/spikes)
    regime_params = {
        0: {"drift": 0.0000, "vol": 0.010, "label": "Chop/Rangebound"},
        1: {"drift": 0.0012, "vol": 0.012, "label": "Bull Trend"},
        2: {"drift": -0.0010, "vol": 0.015, "label": "Bear Trend"},
        3: {"drift": -0.0002, "vol": 0.028, "label": "Volatility Shock"},
    }

    # Regime transition probability matrix (Markov chain with strong persistence)
    # Regimes tend to persist for weeks/months, typical of physical commodities
    transition_matrix = np.array([
        [0.96, 0.02, 0.01, 0.01],  # Chop persists
        [0.02, 0.97, 0.00, 0.01],  # Bull trend persists
        [0.02, 0.00, 0.96, 0.02],  # Bear trend persists
        [0.05, 0.02, 0.03, 0.90],  # Vol shock decays back toward normal regimes
    ])

    regimes = np.zeros(n_days, dtype=int)
    current_regime = 0

    for i in range(n_days):
        current_regime = rng.choice(4, p=transition_matrix[current_regime])
        regimes[i] = current_regime

    # Generate daily log returns based on active regime
    log_returns = np.zeros(n_days)
    for i in range(n_days):
        reg = regimes[i]
        drift = regime_params[reg]["drift"]
        vol = regime_params[reg]["vol"]
        # Add slight auto-correlation to simulate momentum during trends
        momentum = 0.05 * log_returns[i - 1] if i > 0 and reg in (1, 2) else 0.0
        shock = rng.normal(drift + momentum, vol)
        log_returns[i] = shock

    # Compute Close price series
    close_prices = initial_price * np.exp(np.cumsum(log_returns))

    # Generate synthetic Open, High, Low, Volume respecting physical price bounds
    opens = np.zeros(n_days)
    highs = np.zeros(n_days)
    lows = np.zeros(n_days)
    volumes = np.zeros(n_days, dtype=int)

    opens[0] = initial_price
    for i in range(1, n_days):
        # Open is close of yesterday plus small overnight gap
        overnight_gap = rng.normal(0, 0.003 * close_prices[i - 1])
        opens[i] = max(0.50, close_prices[i - 1] + overnight_gap)

    for i in range(n_days):
        op = opens[i]
        cl = close_prices[i]
        bar_max = max(op, cl)
        bar_min = min(op, cl)

        # Intraday wick expansions (log-normal positive offsets)
        upper_wick = abs(rng.exponential(scale=0.006 * cl))
        lower_wick = abs(rng.exponential(scale=0.006 * cl))

        highs[i] = round(bar_max + upper_wick, 2)
        lows[i] = round(max(0.20, bar_min - lower_wick), 2)
        opens[i] = round(op, 2)
        close_prices[i] = round(cl, 2)

        # Volume correlates with volatility regime
        base_vol = 50_000
        vol_multiplier = 2.5 if regimes[i] == 3 else (1.4 if regimes[i] in (1, 2) else 1.0)
        volumes[i] = int(rng.poisson(lam=base_vol * vol_multiplier))

    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": close_prices,
        "Volume": volumes,
    })

    return df


def save_sample_data(
    output_path: Union[str, Path] = "data/synthetic_commodity.csv",
    n_days: int = 1260,
    seed: int = 42,
) -> Path:
    """Generate and save synthetic commodity data to CSV with clear disclaimers."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_commodity_data(n_days=n_days, seed=seed)
    df.to_csv(out_file, index=False)
    logger.info(
        f"[SYNTHETIC DATA GENERATED] Saved {len(df)} rows to: {out_file.resolve()}\n"
        f"  Notice: Synthetic regime-switching series created for demonstration only."
    )
    return out_file


if __name__ == "__main__":
    save_sample_data()
