"""
analysis.py
-----------
Core analytical engine for the FX Intelligence System.
Computes technical indicators, risk metrics, correlation analysis,
volatility regime detection, and economic overlay signals.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# TECHNICAL INDICATORS
# ══════════════════════════════════════════════════════════════════════════════

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(series: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram
    })


def compute_bollinger_bands(series: pd.Series, period=20, std_dev=2) -> pd.DataFrame:
    sma = series.rolling(period).mean()
    std = series.rolling(period).std()
    return pd.DataFrame({
        "upper": sma + std_dev * std,
        "middle": sma,
        "lower": sma - std_dev * std,
        "bandwidth": (2 * std_dev * std) / sma * 100,
        "pct_b": (series - (sma - std_dev * std)) / (2 * std_dev * std)
    })


def compute_atr(ohlc: pd.DataFrame, period=14) -> pd.Series:
    high, low, close = ohlc["High"], ohlc["Low"], ohlc["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def compute_all_indicators(close_prices: pd.DataFrame, ohlc_data: dict) -> dict:
    """Compute full suite of technical indicators for every pair."""
    indicators = {}
    for pair in close_prices.columns:
        s = close_prices[pair].dropna()
        ind = {
            "rsi_14": compute_rsi(s),
            "macd":   compute_macd(s),
            "bb":     compute_bollinger_bands(s),
        }
        if pair in ohlc_data:
            ind["atr_14"] = compute_atr(ohlc_data[pair])
        indicators[pair] = ind
    return indicators


# ══════════════════════════════════════════════════════════════════════════════
# RISK METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0525,
                 periods_per_year: int = 252) -> float:
    """Annualized Sharpe Ratio. Risk-free rate defaults to current approx Fed Funds."""
    excess = returns - risk_free / periods_per_year
    if returns.std() == 0:
        return 0.0
    return float((excess.mean() / returns.std()) * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0525,
                  periods_per_year: int = 252) -> float:
    """Annualized Sortino Ratio — penalizes only downside volatility."""
    excess = returns - risk_free / periods_per_year
    downside = returns[returns < 0].std()
    if downside == 0:
        return 0.0
    return float((excess.mean() / downside) * np.sqrt(periods_per_year))


def max_drawdown(prices: pd.Series) -> dict:
    """Peak-to-trough maximum drawdown with dates."""
    cumulative = (1 + prices.pct_change().dropna()).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_dd = drawdown.min()
    end_date = drawdown.idxmin()
    start_date = cumulative[:end_date].idxmax()
    return {
        "max_drawdown_pct": round(max_dd * 100, 4),
        "start_date": str(start_date.date()),
        "end_date": str(end_date.date()),
        "drawdown_series": drawdown,
    }


def value_at_risk(returns: pd.Series, confidence: float = 0.95,
                  method: str = "historical") -> dict:
    """
    Value at Risk — Historical and Parametric methods.
    confidence: e.g. 0.95 = 95% confidence (5th percentile loss).
    """
    clean = returns.dropna()
    hist_var = float(np.percentile(clean, (1 - confidence) * 100))

    mu, sigma = clean.mean(), clean.std()
    from scipy.stats import norm
    param_var = float(norm.ppf(1 - confidence, mu, sigma))

    # CVaR (Expected Shortfall)
    cvar = float(clean[clean <= hist_var].mean())

    return {
        "VaR_historical": round(hist_var * 100, 4),
        "VaR_parametric": round(param_var * 100, 4),
        "CVaR_expected_shortfall": round(cvar * 100, 4),
        "confidence_level": confidence,
    }


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std() * np.sqrt(periods_per_year) * 100)


def compute_risk_scorecard(close_prices: pd.DataFrame) -> pd.DataFrame:
    """Full risk metrics for all pairs in one clean DataFrame."""
    returns = compute_returns(close_prices)
    rows = []
    for pair in close_prices.columns:
        r = returns[pair].dropna()
        p = close_prices[pair].dropna()
        dd = max_drawdown(p)
        var = value_at_risk(r)
        rows.append({
            "Pair":               pair,
            "Sharpe (1Y)":        round(sharpe_ratio(r), 3),
            "Sortino (1Y)":       round(sortino_ratio(r), 3),
            "Ann. Volatility %":  round(annualized_volatility(r), 2),
            "Max Drawdown %":     dd["max_drawdown_pct"],
            "VaR 95% (daily %)":  var["VaR_historical"],
            "CVaR 95% (daily %)": var["CVaR_expected_shortfall"],
            "Skewness":           round(float(stats.skew(r)), 4),
            "Kurtosis":           round(float(stats.kurtosis(r)), 4),
        })
    return pd.DataFrame(rows).set_index("Pair")


# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION & REGIME ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def rolling_correlation(returns: pd.DataFrame, window: int = 60) -> dict:
    """Rolling pairwise correlations."""
    pairs = list(returns.columns)
    result = {}
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            key = f"{pairs[i]} | {pairs[j]}"
            result[key] = returns[pairs[i]].rolling(window).corr(returns[pairs[j]])
    return result


def detect_volatility_regime(returns: pd.Series, window: int = 20) -> pd.Series:
    """
    Labels market regime as Low / Medium / High volatility
    based on rolling standard deviation quantiles.
    """
    rolling_vol = returns.rolling(window).std() * np.sqrt(252)
    q33 = rolling_vol.quantile(0.33)
    q67 = rolling_vol.quantile(0.67)
    regime = pd.cut(rolling_vol, bins=[-np.inf, q33, q67, np.inf],
                    labels=["Low Vol", "Med Vol", "High Vol"])
    return regime


def compute_carry_score(close_prices: pd.DataFrame, macro: pd.DataFrame) -> pd.Series:
    """
    Simplified carry signal based on US-yield-implied rate differentials.
    Higher score = better carry potential.
    """
    if macro.empty or "US_10Y_Yield" not in macro.columns:
        return pd.Series(dtype=float)

    # Proxy: pairs where USD is quote currency benefit when US rates are high
    usd_quote = ["EUR/USD", "GBP/USD", "AUD/USD", "NZD/USD"]
    usd_base  = ["USD/JPY", "USD/CHF", "USD/CAD", "USD/MXN"]
    latest_rate = macro["US_10Y_Yield"].dropna().iloc[-1]

    scores = {}
    for pair in close_prices.columns:
        if pair in usd_quote:
            scores[pair] = round(-latest_rate * 0.1, 4)   # negative when USD strong
        elif pair in usd_base:
            scores[pair] = round(latest_rate * 0.1, 4)    # positive when USD strong
        else:
            scores[pair] = 0.0
    return pd.Series(scores)


# ══════════════════════════════════════════════════════════════════════════════
# MOMENTUM & TREND SIGNALS
# ══════════════════════════════════════════════════════════════════════════════

def trend_strength_adx(ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index — measures trend strength regardless of direction."""
    high, low, close = ohlc["High"], ohlc["Low"], ohlc["Close"]
    up_move   = high.diff()
    down_move = -low.diff()
    plus_dm   = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm  = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(span=period).mean()

    plus_di  = 100 * pd.Series(plus_dm,  index=close.index).ewm(span=period).mean() / atr_s
    minus_di = 100 * pd.Series(minus_dm, index=close.index).ewm(span=period).mean() / atr_s

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(span=period).mean()
    return adx


def momentum_score(close_prices: pd.DataFrame,
                   lookbacks: list = [5, 20, 60, 120]) -> pd.DataFrame:
    """
    Multi-period momentum (percent return) for each pair.
    Positive = upward momentum vs USD; negative = downward.
    """
    rows = []
    for pair in close_prices.columns:
        s = close_prices[pair].dropna()
        row = {"Pair": pair}
        for lb in lookbacks:
            if len(s) > lb:
                row[f"{lb}D Return %"] = round(((s.iloc[-1] / s.iloc[-lb]) - 1) * 100, 4)
            else:
                row[f"{lb}D Return %"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("Pair")
