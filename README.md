# FX Market Intelligence System

**Author:** Shelby Bearden  
**Stack:** Python · Streamlit · Plotly · scikit-learn · yfinance · FRED API  
**Live Dashboard:** [Launch App](#) *(Streamlit Cloud link — see deployment section)*  
**Type:** End-to-end data engineering + quantitative analysis + machine learning

---

## Overview

A professional-grade foreign exchange market intelligence platform that aggregates live price data across 8 major currency pairs, computes institutional-quality risk metrics, overlays macroeconomic indicators, and generates ML-powered directional signals — all in a single interactive dashboard.

This project is built from 7 years of active FX trading experience combined with rigorous data analytics methodology. Every analytical choice reflects how professional traders and quantitative analysts actually think about currency markets — not textbook theory.

---

## What It Does

### 1. Live Data Pipeline
- Pulls real-time OHLCV data for 8 major FX pairs via Yahoo Finance API
- Fetches 9 macroeconomic series from the Federal Reserve (FRED): Fed Funds Rate, CPI, unemployment, 2Y/10Y yields, GDP growth, ECB policy rate, DXY index, and VIX
- Refreshes automatically on dashboard load (1-hour cache)

### 2. Technical Analysis Engine
- **Candlestick charting** with Bollinger Bands (20/2)
- **RSI (14)** with overbought/oversold thresholds
- **MACD (12/26/9)** with histogram
- **ATR (14)** — average true range for volatility measurement
- **Multi-period momentum** — 5D, 20D, 60D, 120D returns across all pairs

### 3. Institutional Risk Metrics
For every currency pair:
- **Sharpe Ratio** (annualized, risk-free rate = current Fed Funds)
- **Sortino Ratio** (downside-only volatility penalty)
- **Maximum Drawdown** with exact peak/trough dates
- **Value at Risk (95%)** — both historical simulation and parametric
- **CVaR / Expected Shortfall** — tail risk beyond VaR
- **Return distribution** — skewness and excess kurtosis
- **Volatility regime detection** — Low / Medium / High classification via rolling quantiles

### 4. Correlation Analysis
- Full correlation matrix across all selected pairs
- Rolling 60-day pairwise correlations vs EUR/USD benchmark
- Useful for understanding cross-pair relationships and portfolio diversification implications

### 5. ML Directional Signal Model
- **Algorithm:** Gradient Boosting Classifier (GBM)
- **Target:** 5-day forward directional bias (Bullish / Neutral / Bearish)
- **Validation:** Time-series cross-validation (5 splits) — eliminates lookahead bias
- **Feature set:** 20+ engineered features including multi-period momentum, RSI z-score, Bollinger Band position, normalized MACD, mean-reversion z-scores, volatility ratio, and price-vs-MA signals
- **Output:** Signal label + class probabilities + feature importance ranking

### 6. Monte Carlo Price Simulation
- **Method:** Geometric Brownian Motion (GBM) with empirically estimated drift and volatility
- **Scale:** 1,000 simulated paths per run
- **Output:** 5th/25th/75th/95th percentile bands, median path, probability of finishing above current spot

### 7. Macroeconomic Overlay
- Individual indicator time series charts
- **Yield curve spread (10Y − 2Y)** — leading recession indicator, color-coded positive/negative
- Context for understanding macro-driven currency moves

---

## Project Structure

```
project-1-fx-intelligence/
├── src/
│   ├── data_fetcher.py     # Live data pipeline (FX + FRED)
│   ├── analysis.py         # Technical indicators + risk metrics
│   └── models.py           # ML models + Monte Carlo simulation
├── dashboard/
│   └── app.py              # Streamlit dashboard (main entry point)
├── requirements.txt
└── README.md
```

---

## Key Analytical Decisions

**Why Gradient Boosting over simpler models?**  
FX markets are non-linear and regime-dependent. GBM handles feature interactions and non-linearity better than linear models. It also provides native feature importance, which adds interpretability.

**Why time-series cross-validation?**  
Standard k-fold cross-validation creates lookahead bias in time series — future data leaks into training. TimeSeriesSplit preserves temporal order, giving realistic out-of-sample performance estimates.

**Why Sortino over Sharpe for FX?**  
Sharpe treats upside and downside volatility identically. In currency markets — especially when managing carry trades or directional positions — downside risk is what actually matters. Sortino penalizes only the bad volatility.

**Why CVaR in addition to VaR?**  
VaR tells you the loss threshold at a given confidence level but nothing about what happens beyond it. CVaR (Expected Shortfall) gives you the expected loss *given* that you've crossed the VaR threshold. This is the standard institutional risk measure.

---

## Running Locally

```bash
git clone https://github.com/Fueldesk/fx-intelligence
cd fx-intelligence/project-1-fx-intelligence
pip install -r requirements.txt
streamlit run dashboard/app.py
```

No API keys required. All data sources are publicly accessible.

---

## About the Author

Seven years of self-directed FX trading built the domain expertise that informs every analytical choice in this project. The risk metrics, the feature engineering decisions, the macro overlay — these reflect how markets actually behave, not just how textbooks say they should.

Combined with a Data Analytics Professional certification and hands-on experience with Python, SQL, and AI-driven workflow automation, this project represents the intersection of deep market knowledge and technical execution.

**Contact:** [LinkedIn](#) · [GitHub](https://github.com/Fueldesk)
