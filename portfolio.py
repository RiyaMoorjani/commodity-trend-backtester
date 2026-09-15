"""Multi-Asset Commodity Portfolio Backtest Engine.

Simulates a diversified CTA-style portfolio trading across uncorrelated physical sectors:
- Energy: WTI Crude Oil (CL)
- Precious Metals: Gold (GC)
- Industrial Metals: Copper (HG)
- Agriculture: Corn (ZC)

Demonstrates the Fundamental Law of Active Management:
Trading trend following across a diversified basket of uncorrelated commodities smooths
whipsaw losses, dampens individual drawdowns, and significantly enhances the portfolio's
risk-adjusted Sharpe ratio compared to any single commodity in isolation.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtester import BacktestResult, buy_and_hold_benchmark, run_backtest
from src.data_loader import load_and_validate_data
from src.metrics import calculate_metrics, format_metrics_table
from src.strategy import generate_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PORTFOLIO_ASSETS = {
    "Crude Oil (Energy)": "data/crude_oil_real.csv",
    "Gold (Precious Metals)": "data/gold_real.csv",
    "Copper (Industrial Metals)": "data/copper_real.csv",
    "Corn (Agriculture)": "data/corn_real.csv",
}


def run_portfolio_backtest(
    assets: Dict[str, str] = PORTFOLIO_ASSETS,
    total_capital: float = 100_000.0,
    fast_window: int = 20,
    slow_window: int = 50,
    risk_pct: float = 0.015,
    atr_window: int = 14,
    atr_stop_mult: float = 2.0,
    cost_bps: float = 5.0,
    chart_output: Path = Path("reports/portfolio_equity_curve.png"),
) -> Tuple[pd.DataFrame, Dict[str, BacktestResult], dict]:
    """Execute multi-asset diversified commodity portfolio backtest."""
    n_assets = len(assets)
    capital_per_asset = total_capital / n_assets

    individual_results: Dict[str, BacktestResult] = {}
    equity_curves: Dict[str, pd.Series] = {}
    benchmark_curves: Dict[str, pd.Series] = {}

    logger.info(f"Running Multi-Asset Backtest across {n_assets} physical commodity sectors...")
    logger.info(f"Capital allocated per asset: ${capital_per_asset:,.2f} (${total_capital:,.2f} total)")

    for name, path_str in assets.items():
        file_path = Path(path_str)
        if not file_path.exists():
            raise FileNotFoundError(f"Data file missing for {name}: {file_path}. Run scripts/download_real_data.py first.")

        df = load_and_validate_data(file_path)
        signals = generate_signals(df, fast_window=fast_window, slow_window=slow_window, ma_type="sma")
        res = run_backtest(
            signals,
            initial_capital=capital_per_asset,
            risk_pct=risk_pct,
            atr_window=atr_window,
            atr_stop_mult=atr_stop_mult,
            cost_bps=cost_bps,
        )
        bm = buy_and_hold_benchmark(df, initial_capital=capital_per_asset, cost_bps=cost_bps)

        individual_results[name] = res
        equity_curves[name] = res.equity_curve["Equity"]
        benchmark_curves[name] = bm["Equity"]

    # Combine into aligned DataFrame
    strat_matrix = pd.DataFrame(equity_curves).dropna()
    bm_matrix = pd.DataFrame(benchmark_curves).dropna()

    # Align common dates across all commodity exchanges
    common_dates = strat_matrix.index.intersection(bm_matrix.index)
    strat_matrix = strat_matrix.loc[common_dates]
    bm_matrix = bm_matrix.loc[common_dates]

    # Aggregate total portfolio value
    portfolio_equity = strat_matrix.sum(axis=1)
    benchmark_equity = bm_matrix.sum(axis=1)

    port_df = pd.DataFrame(
        {
            "Equity": portfolio_equity,
            "Daily_Return": portfolio_equity.pct_change().fillna(0.0),
        },
        index=common_dates,
    )
    port_df["Peak"] = port_df["Equity"].cummax()
    port_df["Drawdown"] = (port_df["Equity"] - port_df["Peak"]) / port_df["Peak"]

    bm_port_df = pd.DataFrame(
        {
            "Equity": benchmark_equity,
            "Daily_Return": benchmark_equity.pct_change().fillna(0.0),
        },
        index=common_dates,
    )
    bm_port_df["Peak"] = bm_port_df["Equity"].cummax()
    bm_port_df["Drawdown"] = (bm_port_df["Equity"] - bm_port_df["Peak"]) / bm_port_df["Peak"]

    # Aggregate trade logs
    all_trades_list = []
    for name, res in individual_results.items():
        if not res.trade_log.empty:
            t_df = res.trade_log.copy()
            t_df["Asset"] = name
            all_trades_list.append(t_df)

    combined_trade_log = pd.concat(all_trades_list, ignore_index=True) if all_trades_list else pd.DataFrame()

    port_metrics = calculate_metrics(port_df, combined_trade_log, initial_capital=total_capital)
    bm_port_metrics = calculate_metrics(bm_port_df, initial_capital=total_capital)

    # Render Visual Chart
    _plot_portfolio(port_df, bm_port_df, strat_matrix, chart_output)

    # Print Summary Tables
    print("\n" + "=" * 82)
    print("      MULTI-ASSET DIVERSIFIED COMMODITY PORTFOLIO RESULTS")
    print("=" * 82)
    print(format_metrics_table(port_metrics, bm_port_metrics))
    print("=" * 82)

    print("\nINDIVIDUAL COMMODITY BREAKDOWN:")
    print("-" * 82)
    indiv_rows = []
    for name, res in individual_results.items():
        m = calculate_metrics(res.equity_curve, res.trade_log, initial_capital=capital_per_asset)
        indiv_rows.append({
            "Commodity Sector": name,
            "Total Ret": f"{m['Total Return (%)']:+.2f}%",
            "CAGR": f"{m['CAGR (%)']:+.2f}%",
            "Vol": f"{m['Annualized Volatility (%)']:.2f}%",
            "Max DD": f"{m['Max Drawdown (%)']:.2f}%",
            "Trades": m["Total Trades"],
            "Win Rate": f"{m['Win Rate (%)']:.1f}%",
            "Profit Factor": f"{m['Profit Factor']:.2f}",
        })
    print(pd.DataFrame(indiv_rows).to_string(index=False))
    print("-" * 82)

    return port_df, individual_results, port_metrics


def _plot_portfolio(
    port_df: pd.DataFrame,
    bm_df: pd.DataFrame,
    strat_matrix: pd.DataFrame,
    output_path: Path,
) -> None:
    """Render publication-quality 2-panel chart for multi-asset commodity portfolio."""
    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 9),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        sharex=True,
    )

    # Panel 1: Combined Portfolio Equity Curve
    ax1.plot(
        port_df.index,
        port_df["Equity"],
        label="Diversified Commodity Portfolio (Strategy)",
        color="#0052cc",
        linewidth=2.5,
    )
    ax1.plot(
        bm_df.index,
        bm_df["Equity"],
        label="Equal-Weight Commodity Benchmark (Buy & Hold)",
        color="#70757a",
        linestyle="--",
        linewidth=1.8,
    )

    # Individual component curves (muted)
    colors = ["#f59e0b", "#10b981", "#8b5cf6", "#ec4899"]
    for i, col in enumerate(strat_matrix.columns):
        # Scale to portfolio starting capital for visual comparison
        scaled_sub = strat_matrix[col] * (len(strat_matrix.columns))
        ax1.plot(
            strat_matrix.index,
            scaled_sub,
            label=f"{col} (Component)",
            linestyle=":",
            alpha=0.45,
            color=colors[i % len(colors)],
            linewidth=1.2,
        )

    ax1.set_title(
        "Diversified Commodity Futures Portfolio Strategy vs. Buy & Hold Benchmark",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.set_ylabel("Portfolio Value ($)", fontsize=11, fontweight="bold")
    ax1.yaxis.set_major_formatter("${x:,.0f}")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9)

    # Panel 2: Portfolio Drawdown
    ax2.plot(
        port_df.index,
        port_df["Drawdown"] * 100,
        label="Portfolio Drawdown",
        color="#d9381e",
        linewidth=1.8,
    )
    ax2.fill_between(
        port_df.index,
        port_df["Drawdown"] * 100,
        0,
        color="#d9381e",
        alpha=0.25,
    )
    ax2.plot(
        bm_df.index,
        bm_df["Drawdown"] * 100,
        label="Benchmark Basket Drawdown",
        color="#70757a",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
    )
    ax2.set_title("Underwater Portfolio Drawdown (%)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Date", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Drawdown (%)", fontsize=11, fontweight="bold")
    ax2.yaxis.set_major_formatter("{x:.0f}%")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"[PORTFOLIO CHART SAVED] Visual performance chart saved to: {output_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Asset Commodity Portfolio Runner")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Total portfolio capital ($)")
    parser.add_argument("--risk", type=float, default=0.015, help="Risk fraction per trade (e.g. 0.015 = 1.5%)")
    parser.add_argument("--fast", type=int, default=20, help="Fast moving average period")
    parser.add_argument("--slow", type=int, default=50, help="Slow moving average period")
    parser.add_argument("--atr-stop", type=float, default=2.0, help="ATR stop multiple")
    parser.add_argument("--cost-bps", type=float, default=5.0, help="Transaction cost bps")
    parser.add_argument("--report", default="reports/portfolio_equity_curve.png", help="Output PNG path")

    args = parser.parse_args()
    run_portfolio_backtest(
        total_capital=args.capital,
        risk_pct=args.risk,
        fast_window=args.fast,
        slow_window=args.slow,
        atr_stop_mult=args.atr_stop,
        cost_bps=args.cost_bps,
        chart_output=Path(args.report),
    )
