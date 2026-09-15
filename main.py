"""Main Orchestration Script for Systematic Commodity Futures Backtester.

End-to-end workflow:
1. Ingests & validates commodity OHLCV data (or auto-generates realistic synthetic series).
2. Generates dual moving average signals with strict 1-day lag to eliminate lookahead bias.
3. Executes event-driven backtest with ATR position sizing, trailing stops, and turnover fees.
4. Simulates Buy-and-Hold benchmark under identical cost conditions.
5. Computes quantitative desk metrics (Sharpe, Drawdown, Win Rate, Profit Factor, Payoff Ratio).
6. Outputs formatted comparative tables to console.
7. Renders and saves publication-grade dual-panel equity and drawdown charts.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.backtester import buy_and_hold_benchmark, run_backtest
from src.data_loader import load_and_validate_data
from src.generate_sample_data import save_sample_data
from src.metrics import calculate_metrics, format_metrics_table
from src.strategy import generate_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def plot_results(
    strategy_curve: pd.DataFrame,
    benchmark_curve: pd.DataFrame,
    output_path: Path,
) -> None:
    """Render publication-grade 2-panel chart: Equity Curve and Underwater Drawdown."""
    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 8),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        sharex=True,
    )

    # Panel 1: Portfolio Equity Curve
    ax1.plot(
        strategy_curve.index,
        strategy_curve["Equity"],
        label="Commodity Trend-Following Strategy",
        color="#0052cc",
        linewidth=2.0,
    )
    ax1.plot(
        benchmark_curve.index,
        benchmark_curve["Equity"],
        label="Buy & Hold Commodity Benchmark",
        color="#8c95a6",
        linestyle="--",
        linewidth=1.5,
    )
    ax1.set_title("Systematic Commodity Trend Strategy vs. Buy & Hold Benchmark", fontsize=14, fontweight="bold", pad=12)
    ax1.set_ylabel("Portfolio Value ($)", fontsize=11, fontweight="bold")
    ax1.yaxis.set_major_formatter("${x:,.0f}")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panel 2: Underwater Drawdown
    ax2.plot(
        strategy_curve.index,
        strategy_curve["Drawdown"] * 100,
        label="Strategy Drawdown",
        color="#d9381e",
        linewidth=1.5,
    )
    ax2.fill_between(
        strategy_curve.index,
        strategy_curve["Drawdown"] * 100,
        0,
        color="#d9381e",
        alpha=0.25,
    )
    ax2.plot(
        benchmark_curve.index,
        benchmark_curve["Drawdown"] * 100,
        label="Benchmark Drawdown",
        color="#70757a",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
    )
    ax2.set_title("Underwater Drawdown (%)", fontsize=12, fontweight="bold", pad=8)
    ax2.set_xlabel("Date", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Drawdown (%)", fontsize=11, fontweight="bold")
    ax2.yaxis.set_major_formatter("{x:.0f}%")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cccccc")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"[CHART SAVED] Visual performance chart saved to: {output_path.resolve()}")


def run_pipeline(
    data_path: str = "data/synthetic_commodity.csv",
    initial_capital: float = 100_000.0,
    fast_window: int = 20,
    slow_window: int = 50,
    risk_pct: float = 0.01,
    atr_window: int = 14,
    atr_stop_mult: float = 2.0,
    cost_bps: float = 5.0,
    report_image: str = "reports/equity_curve.png",
) -> None:
    """Run full systematic backtesting pipeline."""
    data_file = Path(data_path)

    # 1. Ensure data is present (generate synthetic demo series if missing)
    if not data_file.exists():
        logger.info(f"Data file '{data_file}' not found. Generating synthetic commodity dataset...")
        save_sample_data(data_file)

    # 2. Ingest and strictly validate data
    logger.info("Loading and validating OHLCV price series...")
    df = load_and_validate_data(data_file)
    logger.info(
        f"Data span: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')} "
        f"({len(df)} trading days). Close start: ${df['Close'].iloc[0]:.2f}, end: ${df['Close'].iloc[-1]:.2f}."
    )

    # 3. Generate Signals with mandatory 1-day lag
    logger.info(f"Computing indicators and signals (Fast MA={fast_window}, Slow MA={slow_window}, 1-day shift)...")
    df_signals = generate_signals(df, fast_window=fast_window, slow_window=slow_window, ma_type="sma")

    # 4. Execute Backtest
    logger.info(
        f"Executing backtest (Risk={risk_pct*100}%, ATR Stop={atr_stop_mult}x ATR-{atr_window}, Cost={cost_bps} bps)..."
    )
    result = run_backtest(
        df_signals,
        initial_capital=initial_capital,
        risk_pct=risk_pct,
        atr_window=atr_window,
        atr_stop_mult=atr_stop_mult,
        cost_bps=cost_bps,
    )

    # 5. Compute Benchmark
    logger.info("Computing Buy-and-Hold commodity benchmark...")
    bm_curve = buy_and_hold_benchmark(df, initial_capital=initial_capital, cost_bps=cost_bps)

    # 6. Performance Evaluation
    strat_metrics = calculate_metrics(result.equity_curve, result.trade_log, initial_capital=initial_capital)
    bm_metrics = calculate_metrics(bm_curve, initial_capital=initial_capital)

    # 7. Print Console Reports
    print("\n" + "=" * 78)
    print("      SYSTEMATIC COMMODITY TREND-FOLLOWING BACKTEST RESULTS")
    print("=" * 78)
    print(format_metrics_table(strat_metrics, bm_metrics))
    print("=" * 78)

    # Print trade execution sample
    if not result.trade_log.empty:
        print("\nRECENT COMPLETED TRADES (Sample from Trade Log):")
        print("-" * 78)
        display_trades = result.trade_log.tail(8)[
            ["EntryDate", "ExitDate", "EntryPrice", "ExitPrice", "PnL", "ReturnPct", "ExitReason"]
        ]
        print(display_trades.to_string(index=False))
        print("-" * 78)

    # 8. Render and save visual plots
    chart_path = Path(report_image)
    plot_results(result.equity_curve, bm_curve, chart_path)
    print(f"\n[SUCCESS] Performance chart generated: {chart_path.resolve()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Systematic Commodity Trend Backtester")
    parser.add_argument("--data", default="data/synthetic_commodity.csv", help="Path to OHLCV CSV data")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial portfolio capital ($)")
    parser.add_argument("--fast", type=int, default=20, help="Fast moving average period")
    parser.add_argument("--slow", type=int, default=50, help="Slow moving average period")
    parser.add_argument("--risk", type=float, default=0.01, help="Risk fraction per trade (e.g. 0.01 = 1%)")
    parser.add_argument("--atr-window", type=int, default=14, help="ATR lookback period")
    parser.add_argument("--atr-stop", type=float, default=2.0, help="ATR stop-loss multiple")
    parser.add_argument("--cost-bps", type=float, default=5.0, help="Transaction cost in basis points")
    parser.add_argument("--report", default="reports/equity_curve.png", help="Path to save chart PNG")

    args = parser.parse_args()
    run_pipeline(
        data_path=args.data,
        initial_capital=args.capital,
        fast_window=args.fast,
        slow_window=args.slow,
        risk_pct=args.risk,
        atr_window=args.atr_window,
        atr_stop_mult=args.atr_stop,
        cost_bps=args.cost_bps,
        report_image=args.report,
    )


if __name__ == "__main__":
    main()
