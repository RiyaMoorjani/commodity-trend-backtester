"""Portfolio and Trading Performance Evaluation Metrics.

Why These Specific Metrics (Not RMSE or Accuracy)?
--------------------------------------------------
In machine learning, models are evaluated on root mean squared error (RMSE) or binary
directional accuracy. However, in systematic commodity trend following, ACCURACY IS A
DECEPTIVE METRIC.

A world-class trend-following desk (e.g., Dunn Capital, AHL Man, Winton) frequently exhibits
a WIN RATE BELOW 40% to 45%. If an analyst judged such a strategy solely on "accuracy" or
"hit rate", they would mistakenly conclude the strategy is unviable.

What actually drives trend-following profitability is ASYMMETRY:
1. Cutting losses quickly: ATR trailing stops systematically snip losing trades when market
   action invalidates the thesis, resulting in tightly clustered, small dollar losses.
2. Letting winners run: In strong multi-month physical commodity trends, positions are held
   as the trailing stop ratchets upward, capturing 3x, 5x, or 10x the initial risk.

A system with a 38% win rate and a 2.8:1 payoff ratio (average win / average loss) has a
massively positive mathematical expectancy:
Expectancy = (0.38 * 2.8) - (0.62 * 1.0) = +0.444 R per trade.

Therefore, evaluating Profit Factor, Payoff Ratio, Max Drawdown, and Sharpe Ratio is the
primary signal of institutional trading literacy.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd


def calculate_metrics(
    equity_curve: pd.DataFrame,
    trade_log: Optional[pd.DataFrame] = None,
    risk_free_rate: float = 0.0,
    annualization_factor: int = 252,
    initial_capital: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute comprehensive risk, return, and trade execution metrics.

    Parameters
    ----------
    equity_curve : pd.DataFrame
        DataFrame with ['Equity', 'Daily_Return', 'Drawdown'] indexed by Date.
    trade_log : pd.DataFrame, optional
        DataFrame containing closed trade records with 'PnL' column.
    risk_free_rate : float, default 0.0
        Annual risk-free benchmark rate (e.g. 0.0 for zero-rate or 0.04 for 4% T-Bills).
    annualization_factor : int, default 252
        Number of trading days per calendar year.
    initial_capital : float, optional
        Starting capital at the beginning of period. If None, uses equity_curve['Equity'].iloc[0].

    Returns
    -------
    dict
        Dictionary containing all computed quantitative performance metrics.
    """
    if "Equity" not in equity_curve.columns:
        raise ValueError("equity_curve DataFrame must contain an 'Equity' column.")

    eq = equity_curve["Equity"]
    n_days = len(eq)
    if n_days < 2:
        raise ValueError("Equity curve must contain at least 2 observations.")

    start_equity = float(initial_capital) if initial_capital is not None else float(eq.iloc[0])
    final_equity = float(eq.iloc[-1])

    # 1. Return Metrics
    total_return = (final_equity - start_equity) / start_equity

    # Compute elapsed calendar years
    if isinstance(equity_curve.index, pd.DatetimeIndex):
        start_date = equity_curve.index[0]
        end_date = equity_curve.index[-1]
        calendar_days = max(1, (end_date - start_date).days)
        years = calendar_days / 365.25
    else:
        years = max(0.01, n_days / annualization_factor)

    if years > 0 and final_equity > 0 and start_equity > 0:
        cagr = (final_equity / start_equity) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    # 2. Risk Metrics (Volatility & Drawdown)
    daily_returns = equity_curve["Daily_Return"].fillna(0.0)
    daily_vol = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    ann_vol = daily_vol * np.sqrt(annualization_factor)

    # Sharpe Ratio: Annualized excess return / Annualized volatility
    if ann_vol > 1e-8:
        excess_daily_return = daily_returns - (risk_free_rate / annualization_factor)
        sharpe_ratio = float(excess_daily_return.mean() / daily_vol * np.sqrt(annualization_factor))
    else:
        sharpe_ratio = 0.0

    # Sortino Ratio: Downside deviation
    downside_returns = daily_returns[daily_returns < 0.0]
    downside_std = float(downside_returns.std(ddof=1)) if len(downside_returns) > 1 else 0.0
    ann_downside_vol = downside_std * np.sqrt(annualization_factor)
    if ann_downside_vol > 1e-8:
        sortino_ratio = float((cagr - risk_free_rate) / ann_downside_vol)
    else:
        sortino_ratio = 0.0

    # Drawdown calculations
    peak = eq.cummax()
    drawdown = (eq - peak) / peak
    max_drawdown = float(drawdown.min())  # Negative float, e.g. -0.15 for 15%

    # Calmar Ratio: CAGR / Max Drawdown
    calmar_ratio = float(cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-6 else 0.0

    # Max Drawdown Duration (consecutive days below peak)
    is_in_dd = drawdown < 0.0
    dd_durations = (~is_in_dd).cumsum()[is_in_dd].value_counts()
    max_dd_duration_days = int(dd_durations.max()) if not dd_durations.empty else 0

    # 3. Trade Log Analytics
    trade_metrics = _analyze_trades(trade_log)

    return {
        "Initial Capital ($)": start_equity,
        "Final Equity ($)": final_equity,
        "Total Return (%)": total_return * 100.0,
        "CAGR (%)": cagr * 100.0,
        "Annualized Volatility (%)": ann_vol * 100.0,
        "Sharpe Ratio": sharpe_ratio,
        "Sortino Ratio": sortino_ratio,
        "Max Drawdown (%)": max_drawdown * 100.0,
        "Max DD Duration (Days)": max_dd_duration_days,
        "Calmar Ratio": calmar_ratio,
        **trade_metrics,
    }


def _analyze_trades(trade_log: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Extract granular trade execution analytics from completed trade log."""
    if trade_log is None or trade_log.empty or "PnL" not in trade_log.columns:
        return {
            "Total Trades": 0,
            "Winning Trades": 0,
            "Losing Trades": 0,
            "Win Rate (%)": 0.0,
            "Profit Factor": 0.0,
            "Average Trade PnL ($)": 0.0,
            "Average Win ($)": 0.0,
            "Average Loss ($)": 0.0,
            "Payoff Ratio (Avg Win / Avg Loss)": 0.0,
            "Max Winning Trade ($)": 0.0,
            "Max Losing Trade ($)": 0.0,
        }

    pnls = trade_log["PnL"].dropna()
    total_trades = len(pnls)

    if total_trades == 0:
        return {
            "Total Trades": 0,
            "Winning Trades": 0,
            "Losing Trades": 0,
            "Win Rate (%)": 0.0,
            "Profit Factor": 0.0,
            "Average Trade PnL ($)": 0.0,
            "Average Win ($)": 0.0,
            "Average Loss ($)": 0.0,
            "Payoff Ratio (Avg Win / Avg Loss)": 0.0,
            "Max Winning Trade ($)": 0.0,
            "Max Losing Trade ($)": 0.0,
        }

    wins = pnls[pnls > 0.0]
    losses = pnls[pnls < 0.0]

    n_wins = len(wins)
    n_losses = len(losses)
    win_rate = (n_wins / total_trades) * 100.0

    gross_profit = float(wins.sum()) if n_wins > 0 else 0.0
    gross_loss = abs(float(losses.sum())) if n_losses > 0 else 0.0

    if gross_loss > 1e-6:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    avg_win = float(wins.mean()) if n_wins > 0 else 0.0
    avg_loss = abs(float(losses.mean())) if n_losses > 0 else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 1e-6 else 0.0

    return {
        "Total Trades": total_trades,
        "Winning Trades": n_wins,
        "Losing Trades": n_losses,
        "Win Rate (%)": win_rate,
        "Profit Factor": profit_factor,
        "Average Trade PnL ($)": float(pnls.mean()),
        "Average Win ($)": avg_win,
        "Average Loss ($)": avg_loss,
        "Payoff Ratio (Avg Win / Avg Loss)": payoff_ratio,
        "Max Winning Trade ($)": float(pnls.max()) if total_trades > 0 else 0.0,
        "Max Losing Trade ($)": float(pnls.min()) if total_trades > 0 else 0.0,
    }


def format_metrics_table(strategy_metrics: Dict[str, Any], benchmark_metrics: Dict[str, Any]) -> str:
    """Format strategy and benchmark metrics side-by-side into a clean ASCII table."""
    headers = ["Metric", "Strategy (Trend)", "Benchmark (Buy & Hold)"]
    rows = []

    # Map of metric keys and their display format
    display_keys = [
        ("Initial Capital ($)", "${:,.2f}"),
        ("Final Equity ($)", "${:,.2f}"),
        ("Total Return (%)", "{:+.2f}%"),
        ("CAGR (%)", "{:+.2f}%"),
        ("Annualized Volatility (%)", "{:.2f}%"),
        ("Sharpe Ratio", "{:.2f}"),
        ("Sortino Ratio", "{:.2f}"),
        ("Max Drawdown (%)", "{:.2f}%"),
        ("Max DD Duration (Days)", "{:,} d"),
        ("Calmar Ratio", "{:.2f}"),
        ("Total Trades", "{:,}"),
        ("Win Rate (%)", "{:.2f}%"),
        ("Profit Factor", "{:.2f}"),
        ("Average Win ($)", "${:,.2f}"),
        ("Average Loss ($)", "${:,.2f}"),
        ("Payoff Ratio (Avg Win / Avg Loss)", "{:.2f}"),
    ]

    for key, fmt in display_keys:
        strat_val = strategy_metrics.get(key, "N/A")
        bench_val = benchmark_metrics.get(key, "N/A")

        strat_str = fmt.format(strat_val) if isinstance(strat_val, (int, float)) and not np.isinf(strat_val) else str(strat_val)
        bench_str = fmt.format(bench_val) if isinstance(bench_val, (int, float)) and not np.isinf(bench_val) else str(bench_val)

        rows.append((key, strat_str, bench_str))

    # Calculate column widths
    col_w0 = max(len(h[0]) for h in rows + [(headers[0], "", "")]) + 2
    col_w1 = max(len(h[1]) for h in rows + [("", headers[1], "")]) + 4
    col_w2 = max(len(h[2]) for h in rows + [("", "", headers[2])]) + 4

    border = f"+{'-' * col_w0}+{'-' * col_w1}+{'-' * col_w2}+"
    header_line = f"| {headers[0]:<{col_w0 - 2}} | {headers[1]:^{col_w1 - 2}} | {headers[2]:^{col_w2 - 2}} |"

    lines = [border, header_line, border]
    for key, s_val, b_val in rows:
        lines.append(f"| {key:<{col_w0 - 2}} | {s_val:>{col_w1 - 2}} | {b_val:>{col_w2 - 2}} |")
    lines.append(border)

    return "\n".join(lines)
