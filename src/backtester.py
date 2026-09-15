"""Execution and Backtesting Engine with Institutional Risk Mechanics.

Separation of Concerns:
The Strategy module answers "what is the market direction"; the Backtester answers
"how much capital to risk, and how to rigorously control the downside". Keeping
these decoupled reflects actual trading desk architecture, where execution algorithms
and risk controllers operate independently of signal generation.

Key Desk Mechanics Implemented:
1. Volatility-Based Position Sizing: Risk is held constant as a percentage of capital
   rather than buying fixed lot sizes. Higher ATR reduces contract count; low ATR increases it.
2. ATR-Based Trailing Stop-Loss: Stops trail upward as prices rise and are never loosened.
   Risk checks strictly precede strategy exit/entry checks.
3. Realistic Transaction Costs: Turnover-based basis point (bps) deductions on both entry
   and exit.
4. Mark-to-Market (MTM) Daily Equity Curve: True daily valuation including open position PnL,
   essential for precise drawdown calculations.
5. Buy-and-Hold Benchmark: Unbiased baseline comparison with identical starting capital and fees.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from src.indicators import average_true_range

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Record of a single completed round-trip trade."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    return_pct: float
    holding_days: int
    exit_reason: str  # 'Stop-Loss' or 'Signal Exit'
    total_costs: float


@dataclass
class BacktestResult:
    """Encapsulates backtest outputs."""

    equity_curve: pd.DataFrame
    trades: List[Trade]
    trade_log: pd.DataFrame
    initial_capital: float
    final_equity: float
    total_costs: float
    params: Dict[str, Any] = field(default_factory=dict)


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    risk_pct: float = 0.01,  # 1% equity risk per trade
    atr_window: int = 14,
    atr_stop_mult: float = 2.0,  # Stop distance = 2 * ATR
    cost_bps: float = 5.0,  # 5 bps = 0.0005 of notional turnover
    max_leverage: float = 1.0,  # Cap max notional at 100% of equity (conservative unleveraged proxy)
    entry_on_crossover_only: bool = True,  # Enter only on fresh bullish crossovers
) -> BacktestResult:
    """Execute event-driven daily backtest with volatility sizing and trailing stops.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ['Open', 'High', 'Low', 'Close', 'signal'] and DatetimeIndex.
    initial_capital : float, default 100,000.0
        Starting portfolio capital in dollars.
    risk_pct : float, default 0.01
        Fraction of portfolio equity risked on each new trade.
    atr_window : int, default 14
        Period for Average True Range volatility calculation.
    atr_stop_mult : float, default 2.0
        Multiple of ATR used to set stop-loss distance.
    cost_bps : float, default 5.0
        Transaction cost in basis points (5 bps = 0.05% per turnover).
    max_leverage : float, default 1.0
        Maximum allowable notional exposure relative to equity.
    entry_on_crossover_only : bool, default True
        If True, enters only on fresh bullish crossovers (signal switches from 0 to 1).
        If stopped out during a trend, stays flat until the next crossover.
        If False, re-enters on any day signal == 1 when flat (after current bar).

    Returns
    -------
    BacktestResult
        Object containing daily equity curve, list of trades, and summary metrics.
    """
    if "signal" not in df.columns:
        raise ValueError("DataFrame must contain 'signal' column. Run strategy.generate_signals first.")

    required = ["Open", "High", "Low", "Close"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"DataFrame missing required price column: '{col}'")

    data = df.copy()

    # Ensure ATR is computed
    if "ATR" not in data.columns:
        data["ATR"] = average_true_range(data, window=atr_window, smoothing="wilder")

    cost_rate = cost_bps / 10_000.0

    n = len(data)
    dates = data.index

    # Pre-allocate arrays for performance tracking
    equity = np.zeros(n)
    cash_arr = np.zeros(n)
    position_arr = np.zeros(n)
    stop_level_arr = np.zeros(n)

    # State variables
    cash = initial_capital
    position = 0.0  # Number of contracts/units held
    entry_price = 0.0
    entry_date = None
    trailing_stop = 0.0
    total_accumulated_costs = 0.0
    trades: List[Trade] = []

    for i in range(n):
        current_date = dates[i]
        op = data["Open"].iloc[i]
        hi = data["High"].iloc[i]
        lo = data["Low"].iloc[i]
        cl = data["Close"].iloc[i]
        sig = data["signal"].iloc[i]
        # Use previous day's ATR for execution sizing and stop calculation
        # to guarantee strict zero-lookahead at market open
        prev_atr = data["ATR"].iloc[i - 1] if i > 0 else data["ATR"].iloc[i]
        if np.isnan(prev_atr) or prev_atr <= 0:
            prev_atr = max(0.01, cl * 0.02)  # Fallback 2% price proxy if ATR warming up

        # ---------------------------------------------------------------------
        # STEP 1: RISK FIRST — CHECK TRAILING STOP ON ACTIVE POSITION
        # ---------------------------------------------------------------------
        stop_triggered = False
        if position > 0:
            # Did today's Low breach the active trailing stop?
            if lo <= trailing_stop:
                stop_triggered = True
                # Realistic fill: if market gapped below stop at Open, filled at Open; otherwise at stop
                exit_fill = min(op, trailing_stop)
                notional = position * exit_fill
                trade_cost = notional * cost_rate
                realized_pnl = (exit_fill - entry_price) * position - trade_cost
                cash += notional - trade_cost
                total_accumulated_costs += trade_cost

                holding_days = (current_date - entry_date).days if entry_date else 1
                return_pct = (exit_fill - entry_price) / entry_price

                trades.append(
                    Trade(
                        entry_date=entry_date,
                        exit_date=current_date,
                        entry_price=entry_price,
                        exit_price=exit_fill,
                        size=position,
                        pnl=realized_pnl,
                        return_pct=return_pct,
                        holding_days=holding_days,
                        exit_reason="Stop-Loss",
                        total_costs=trade_cost,
                    )
                )
                position = 0.0
                trailing_stop = 0.0
                entry_date = None

        # ---------------------------------------------------------------------
        # STEP 2: STRATEGY EXIT OR TRAILING STOP UPDATE (IF STILL IN POSITION)
        # ---------------------------------------------------------------------
        if position > 0 and not stop_triggered:
            # Check strategy signal exit (crossover reversed, signal=0)
            if sig == 0:
                exit_fill = op  # Executed at Open upon noticing lagged signal == 0
                notional = position * exit_fill
                trade_cost = notional * cost_rate
                realized_pnl = (exit_fill - entry_price) * position - trade_cost
                cash += notional - trade_cost
                total_accumulated_costs += trade_cost

                holding_days = (current_date - entry_date).days if entry_date else 1
                return_pct = (exit_fill - entry_price) / entry_price

                trades.append(
                    Trade(
                        entry_date=entry_date,
                        exit_date=current_date,
                        entry_price=entry_price,
                        exit_price=exit_fill,
                        size=position,
                        pnl=realized_pnl,
                        return_pct=return_pct,
                        holding_days=holding_days,
                        exit_reason="Signal Exit",
                        total_costs=trade_cost,
                    )
                )
                position = 0.0
                trailing_stop = 0.0
                entry_date = None
            else:
                # Still holding: update trailing stop based on today's High
                # Stop = High - (ATR * mult), only ratcheted upward
                new_stop = hi - (atr_stop_mult * prev_atr)
                trailing_stop = max(trailing_stop, new_stop)

        # ---------------------------------------------------------------------
        # STEP 3: ENTRY LOGIC (IF FLAT AND BULLISH SIGNAL PRESENT)
        # ---------------------------------------------------------------------
        prev_sig = data["signal"].iloc[i - 1] if i > 0 else 0
        should_enter = False
        if position == 0 and sig == 1 and not stop_triggered:
            if entry_on_crossover_only:
                should_enter = (prev_sig == 0)
            else:
                should_enter = True

        if should_enter:
            # Current portfolio mark-to-market is strictly cash
            current_equity = cash
            dollar_risk = current_equity * risk_pct
            stop_distance = atr_stop_mult * prev_atr

            if stop_distance > 0:
                # Volatility-based sizing: Size = Dollar Risk / Stop Distance
                target_size = dollar_risk / stop_distance

                # Ensure position notional doesn't exceed maximum leverage capacity
                max_allowed_units = (current_equity * max_leverage) / op
                size = min(target_size, max_allowed_units)

                # Require meaningful position size
                if size > 0.001:
                    entry_fill = op
                    notional = size * entry_fill
                    entry_cost = notional * cost_rate

                    if cash >= (notional + entry_cost):
                        cash -= (notional + entry_cost)
                        position = size
                        entry_price = entry_fill
                        entry_date = current_date
                        # Initial stop below entry
                        trailing_stop = entry_fill - stop_distance
                        total_accumulated_costs += entry_cost

        # ---------------------------------------------------------------------
        # STEP 4: DAILY MARK-TO-MARKET PORTFOLIO VALUATION
        # ---------------------------------------------------------------------
        current_mtm_equity = cash + (position * cl)
        equity[i] = current_mtm_equity
        cash_arr[i] = cash
        position_arr[i] = position
        stop_level_arr[i] = trailing_stop if position > 0 else np.nan

    # Assemble daily equity curve DataFrame
    eq_df = pd.DataFrame(
        {
            "Close": data["Close"],
            "Position": position_arr,
            "Cash": cash_arr,
            "Equity": equity,
            "StopLevel": stop_level_arr,
        },
        index=dates,
    )

    eq_df["Daily_Return"] = eq_df["Equity"].pct_change().fillna(0.0)
    eq_df["Peak"] = eq_df["Equity"].cummax()
    eq_df["Drawdown"] = (eq_df["Equity"] - eq_df["Peak"]) / eq_df["Peak"]

    # Convert trades into structured DataFrame
    if trades:
        trade_log = pd.DataFrame([
            {
                "EntryDate": t.entry_date,
                "ExitDate": t.exit_date,
                "EntryPrice": round(t.entry_price, 2),
                "ExitPrice": round(t.exit_price, 2),
                "Size": round(t.size, 3),
                "PnL": round(t.pnl, 2),
                "ReturnPct": round(t.return_pct * 100, 2),
                "HoldingDays": t.holding_days,
                "ExitReason": t.exit_reason,
                "Costs": round(t.total_costs, 2),
            }
            for t in trades
        ])
    else:
        trade_log = pd.DataFrame(columns=[
            "EntryDate", "ExitDate", "EntryPrice", "ExitPrice", "Size",
            "PnL", "ReturnPct", "HoldingDays", "ExitReason", "Costs"
        ])

    return BacktestResult(
        equity_curve=eq_df,
        trades=trades,
        trade_log=trade_log,
        initial_capital=initial_capital,
        final_equity=equity[-1],
        total_costs=round(total_accumulated_costs, 2),
        params={
            "risk_pct": risk_pct,
            "atr_window": atr_window,
            "atr_stop_mult": atr_stop_mult,
            "cost_bps": cost_bps,
            "max_leverage": max_leverage,
        },
    )


def buy_and_hold_benchmark(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Compute buy-and-hold benchmark equity curve with realistic trading costs.

    Invests 100% of initial capital at the first available Open price, applies
    entry transaction cost, marks to market daily, and applies exit cost on the final bar.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'Open' and 'Close' columns and DatetimeIndex.
    initial_capital : float, default 100_000.0
        Starting portfolio capital in dollars.
    cost_bps : float, default 5.0
        Transaction friction in basis points.

    Returns
    -------
    pd.DataFrame
        DataFrame with ['Equity', 'Daily_Return', 'Peak', 'Drawdown'] indexed by Date.
    """
    cost_rate = cost_bps / 10_000.0
    first_open = df["Open"].iloc[0]
    last_close = df["Close"].iloc[-1]

    # Buy as many units as capital allows after entry transaction cost
    units = initial_capital / (first_open * (1.0 + cost_rate))

    # Daily MTM equity
    bm_equity = units * df["Close"].copy()

    # Deduct theoretical final exit cost on the last day
    bm_equity.iloc[-1] = (units * last_close) * (1.0 - cost_rate)

    bm_df = pd.DataFrame({"Equity": bm_equity}, index=df.index)
    bm_df["Daily_Return"] = bm_df["Equity"].pct_change().fillna(0.0)
    bm_df["Peak"] = bm_df["Equity"].cummax()
    bm_df["Drawdown"] = (bm_df["Equity"] - bm_df["Peak"]) / bm_df["Peak"]

    return bm_df
