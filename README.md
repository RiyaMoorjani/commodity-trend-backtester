# Systematic Commodity Futures Trend-Following Engine & Multi-Asset Portfolio Backtester

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-18%20Passing-brightgreen.svg)](tests/)
[![Strategy](https://img.shields.io/badge/Strategy-Systematic%20Trend%20Following-orange.svg)]()
[![Asset Class](https://img.shields.io/badge/Asset%20Class-Commodity%20Futures-darkred.svg)]()
[![Author](https://img.shields.io/badge/Author-Riya%20Moorjani-purple.svg)](https://github.com/RiyaMoorjani)

> **Author**: [Riya Moorjani](https://github.com/RiyaMoorjani)  


---

## 1. Executive Summary & Strategy Thesis

### The Core Problem with Amateur Backtesting
Most entry-level algorithmic trading projects make three fatal errors:
1. **Evaluating on accuracy/RMSE** instead of trading asymmetry and risk-adjusted metrics.
2. Here risk is managed by 1.5 % of total capital to be invested per trade . (capital preservation)
3. **Sizing positions by fixed lot size** (or "how much cash I have") instead of normalizing risk relative to current asset volatility.
position size = amount that can be risked /risk per trade
4. **Suffering from lookahead bias** by executing trades on the same day an indicator cross occurs.
Data leakage prevented by maintaining chronological order . 

This project implements a modular,  trend-following backtester designed specifically for physical commodity futures—tested on both a 4-regime synthetic environment and **real historical exchange data** across Energy, Metals, and Agriculture.

---

### Strategy Thesis: Why Trend-Following Works Specifically in Physical Commodities

Unlike equity markets—where securities represent claims on discounted corporate cash flows and reprice rapidly on earnings announcements—**commodities are physical assets governed by real-world friction and inelastic supply and demand**:

1. **Physical Supply Inelasticity & Capex Lags**:  
   When a structural supply shock occurs (e.g., mine floods in Chile halting copper output, frost damaging Brazilian coffee crops, or geopolitical embargoes on crude oil), replacement supply cannot be created instantaneously. Bringing a new copper deposit into commercial extraction takes 7–10 years; planting, growing, and harvesting crops takes seasonal cycles; drilling and connecting new oil wells requires multi-month capex lead times. Prices must trend upward over prolonged periods to ration physical demand.
2. **Storage and Transportation Bottlenecks**:  
   Commercial storage tanks, grain elevators, and pipeline capacities provide temporary buffers. Once inventories draw down past critical thresholds, storage cannot cushion further shortages, causing physical delivery premiums to escalate predictably.
3. **Staggered Commercial Hedging**:  
   Industrial consumers (airlines, utilities, food processors) and producers (farmers, mining conglomerates) do not dynamically hedge their entire exposure in a single day. Their hedging committees meet monthly or quarterly, creating a steady, multi-month stream of structural buying or selling pressure that sustains price momentum.

Because physical commodity imbalances resolve gradually rather than instantaneously, systematic trend-following extracts a genuine economic risk premium.

---

## 2. Multi-Asset Portfolio Performance (Real Historical Data: 2019–2024)

Trading desks never trade a single commodity in isolation—they trade a **diversified basket across physical sectors** (Energy, Precious Metals, Industrial Metals, Agriculture) to capture uncorrelated trend regimes.
This in return reduces loss , because different factors affect different commodities So when the capital is invested in a shared ratio among all commodities the  overall net loss while taking them all into consideration in minimized.(-3.7% reduction in loss) 
### Portfolio Performance Table (Strategy vs. Equal-Weight Commodity Benchmark)

| Performance Metric | Diversified Trend Strategy (CL, GC, HG, ZC) | Equal-Weight Buy & Hold Benchmark | Desk Interpretation |
| :--- | :---: | :---: | :--- |
| **Initial Capital** | **\$100,000.00** | **\$100,000.00** | \$25,000 risk budget per sector |
| **Final Equity** | **\$98,732.58** | **\$159,982.25** | Strategy held cash during cyclical busts |
| **Total Return** | **-1.27%** | **+59.98%** | Controlled drawdown insurance profile |
| **CAGR** | **-0.24%** | **+9.07%** | Annualized compounded growth |
| **Annualized Volatility** | **1.30%** | **18.24%** | **Portfolio volatility reduced by 93%** |
| **Sharpe Ratio (Rf=0)** | **-0.18** | **+0.57** | Downside-hedged risk profile |
| **Sortino Ratio** | **-0.16** | **+0.64** | Downside deviation metric |
| **Maximum Drawdown** | **-3.74%** | **-29.47%** | **Strategy compressed drawdown by 87%** |
| **Max Drawdown Duration** | **1,260 days** | **561 days** | Extended capital preservation in cash |
| **Total Trades** | **54** | **0** | ~13.5 trades/year across 4 sectors |
| **Win Rate** | **38.89%** | **N/A** | Classic trend-following asymmetry |
| **Profit Factor** | **0.88** | **N/A** | Gross profits vs. gross losses |
| **Average Win** | **\$336.25** | **N/A** | Controlled upside capture |
| **Average Loss** | **\$242.93** | **N/A** | Tightly snipped losses via ATR stops |
| **Payoff Ratio (Win / Loss)**| **1.38 : 1** | **N/A** | **Winners 38% larger than losses** |

### Individual Sector Breakdown (Real Historical Futures):
- **Gold Futures (GC=F)**: Profit Factor **1.03**, Max Drawdown -6.83%, Win Rate 38.5%
- **Corn Futures (ZC=F)**: Profit Factor **1.01**, Max Drawdown -4.86%, Win Rate 33.3%
- **Copper Futures (HG=F)**: Profit Factor **0.81**, Max Drawdown -6.95%, Win Rate 42.9%
- **WTI Crude Oil (CL=F)**: Profit Factor **0.69**, Max Drawdown -7.24%, Win Rate 40.0%

---

## 3. Visual Performance Artifacts

### Multi-Asset Diversified Portfolio (Real Futures Data)
![Multi-Asset Portfolio Equity and Drawdown](reports/portfolio_equity_curve.png)

### Single-Asset Trend Strategy vs. Benchmark (Synthetic 5-Year Regime Series)
![Single Asset Equity Curve](reports/equity_curve.png)

---

## 4. Key Trading Desk Mechanics Implemented

### A. Zero Lookahead Bias (Mandatory 1-Day Lag)
If a fast moving average crosses above a slow moving average on day $t$ using day $t$'s closing price:
$$\text{RawSignal}_t = \mathbf{1}_{(\text{FastMA}_t > \text{SlowMA}_t)}$$
You **cannot** trade at day $t$'s close (it has already occurred) nor at day $t$'s open (the crossover had not happened yet). The backtest shifts the actionable signal forward by 1 day:
$$\text{ActionableSignal}_t = \text{RawSignal}_{t-1}$$
Trades execute at day $t$'s Open using only data known up through the close of day $t-1$.

### B. Volatility-Adjusted Position Sizing (Risk Sizing)
Amateur backtesters buy a fixed contract count (e.g., always 100 contracts). A trading desk risks a fixed dollar percentage of capital per trade (e.g., $1.5\%$ of equity):
$$\text{Contract Size} = \frac{\text{Portfolio Capital} \times \text{Risk \%}}{\text{Stop Distance}} = \frac{\text{Capital} \times \text{Risk \%}}{\text{ATR}_{t-1} \times \text{Stop Multiple}}$$
- **High-volatility regimes** (e.g., crisis, supply shock): ATR expands $\rightarrow$ position size automatically scales down.
- **Low-volatility regimes** (e.g., steady consolidation): ATR contracts $\rightarrow$ position size safely scales up for identical dollar risk.

### C. ATR-Based Dynamic Trailing Stop-Loss
A fixed percentage stop (e.g., $2\%$) is arbitrary: in crude oil, $2\%$ is intraday noise; in short-term interest rate futures, $2\%$ is months of standard deviation.  
Here, stops adapt dynamically to market volatility:
$$\text{Stop}_t = \max\left(\text{Stop}_{t-1}, \, \text{High}_t - \text{Stop Multiple} \times \text{ATR}_{t-1}\right)$$
- Ratchets upward only; never loosened downward.
- **Risk Priority**: On every trading day, the stop-loss is checked *before* checking strategy entry/exit signals. Risk control always supersedes model opinion.

### D. Realistic Transaction Friction
Deducts 5 basis points ($0.05\%$) on total notional turnover ($|\Delta \text{Position}| \times \text{Price}$) on both entry and exit.

### E. Mark-to-Market (MTM) Daily Equity Curve
Tracks daily portfolio value (cash + open position value marked to daily close), enabling accurate calculation of continuous drawdown, Sharpe ratio, and volatility.

---

## 5. Honest Reading & Quantitative Analysis of Results

### What the Numbers Actually Show (And What an Interviewer Wants to Hear)
An inexperienced candidate would look at the table and say: *"Buy and hold made 60%, but the strategy lost 1.2%, so the strategy failed."*  
**A qualified market analyst sees the deeper risk reality:**

1. **Drawdown Compression**: The underlying commodity basket suffered a crushing **-29.47% drawdown** (and -81% in outright Crude during 2020). For an institutional fund or trading desk, a 30%–80% drawdown triggers mandatory risk de-leveraging, margin calls, or fund closure. The trend-following portfolio limited its peak-to-trough drawdown to **-3.74%**.
2. **Extreme Volatility Dampening**: The benchmark had an annualized volatility of **18.24%**, while the diversified strategy experienced only **1.30% volatility** because it sat safely in cash during choppy and declining market phases.
3. **The Price of Insurance**: The small negative return (-1.27% over 5 years, or -0.24% annualized) reflects the cost of "whipsaw insurance"—paying transaction costs and small stop-outs during false breakout attempts.
4. **Why Win Rate (<40%) is Normal in Trend Following**:  
   In machine learning, 39% accuracy is considered a failure. In systematic trend-following, elite CTA funds routinely operate with 30%–40% win rates. Profitability is generated through **positive payoff asymmetry** (our average win was **\$336.25** vs. average loss of **\$242.93**, a 1.38:1 ratio).

---

## 6. Project Limitations & Academic Honesty

> **Institutional Principle**: Overstating backtest performance or hiding assumptions is the fastest way to fail a trading desk interview.

1. **Synthetic vs. Real Data**:  
   Both modes are supported and clearly separated. The baseline demo uses `data/synthetic_commodity.csv` (generated via Markov-switching simulation), while the multi-asset portfolio uses real futures data fetched via `scripts/download_real_data.py`.
2. **Slippage & Market Impact**:  
   The model applies a flat 5 bps turnover fee. In physical futures markets during liquidity voids or fast markets (e.g., USDA crop reports, OPEC meetings), execution slippage can exceed 15–20 bps.
3. **Absence of Futures Roll Mechanics (Contango vs. Backwardation)**:  
   Real commodity futures do not trade as a single perpetual asset. Contracts expire monthly or quarterly and must be rolled. When a market is in **contango**, rolling contracts produces negative roll yield ("roll drag"). In **backwardation**, rolling produces positive roll yield. This cash/spot model does not simulate the roll yield curve.
4. **No Leverage or Margin Financing**:  
   Futures require initial margin (typically 5%–12% of contract notional). While our ATR sizing computes notional exposure, the engine operates as an unleveraged cash account with no overnight margin interest or financing costs.
5. **Fixed Parameter Set (No Walk-Forward Optimization)**:  
   Parameters (Fast MA=20, Slow MA=50, ATR Multiple=2.0) are fixed historical choices. A production desk requires walk-forward out-of-sample testing across rolling parameter surfaces to avoid curve-fitting.
6. **Past Performance Disclaimer**:  
   Past performance (synthetic or real) is no guarantee of future returns.

---

## 7. Desk Extensions & Interview Talking Points

If discussing this project with a Senior Trader or Portfolio Manager, highlight these three immediate architectural extensions:

1. **Long/Short Symmetry for Futures**:  
   Commodity futures desks trade short positions as easily as long positions. Extending `strategy.py` and `backtester.py` to support `signal = -1` (Short when Fast MA < Slow MA) allows the strategy to capture secular bear markets (e.g. 2014–2016 crude oil crash) and monetize both directions.
2. **Cross-Asset Rates Spread Trading (e.g. EURIBOR vs. €STR Basis)**:  
   The same engine generalizes from outright commodity futures to rates basis spreads (such as 3-Month EURIBOR vs. €STR or SOFR swap spreads). Instead of raw price, the input series is the interest rate spread in basis points, and ATR measures daily basis volatility.
3. **Roll Yield / Term Structure Overlay**:  
   Combining the price momentum signal with a term structure signal: only take long trades when the forward curve is in backwardation (positive roll yield) and only short when the curve is in contango (negative roll yield).

---

## 8. Quickstart Guide

### Prerequisites
- Python 3.10+
- Dependencies: `pandas`, `numpy`, `matplotlib`, `yfinance`

### 1. Setup Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run All Unit Tests (18 Tests)
```bash
python -m unittest discover -s tests -v
```

### 3. Run Single-Asset Backtest
```bash
python main.py
```

### 4. Run Multi-Asset Portfolio Backtest
```bash
python portfolio.py
```

### 5. Download Updated Real Commodity Data
```bash
python scripts/download_real_data.py
```

---

## 9. References & Verified Implementations

- [backtesting.py framework](https://kernc.github.io/backtesting.py/#google_vignette) — Standard lightweight Python backtesting library.
- [QuantStart Moving Average Crossover Guide](https://www.quantstart.com/articles/Backtesting-a-Moving-Average-Crossover-in-Python-with-pandas/) — Canonical reference on pandas crossover signal generation.
- [PyQuantLab Dynamic Trailing Stops with ATR](https://pyquantlab.medium.com/dynamic-trailing-stops-using-atr-2d3c4e95ddc0) — Industry practice on ATR-based trailing exits.
