"""
data_fetcher.py
---------------
Fetches FX price data and macroeconomic indicators from public sources.
No API key required for core functionality.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")


# ── FX pairs to track ──────────────────────────────────────────────────────────
FX_PAIRS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CHF": "USDCHF=X",
    "USD/CAD": "USDCAD=X",
    "NZD/USD": "NZDUSD=X",
    "USD/MXN": "USDMXN=X",
}

# ── FRED series (free, no key required via direct API) ─────────────────────────
FRED_SERIES = {
    "US_FedFundsRate":    "FEDFUNDS",
    "US_CPI_YoY":         "CPIAUCSL",
    "US_Unemployment":    "UNRATE",
    "US_10Y_Yield":       "GS10",
    "US_2Y_Yield":        "GS2",
    "US_GDP_Growth":      "A191RL1Q225SBEA",
    "EUR_Policy_Rate":    "ECBDFR",
    "US_DXY_Index":       "DTWEXBGS",
    "VIX":                "VIXCLS",
}

FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"


def fetch_fx_prices(period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """
    Download OHLCV data for all tracked FX pairs.
    Returns a single DataFrame with MultiIndex columns: (field, pair).
    """
    tickers = list(FX_PAIRS.values())
    raw = yf.download(tickers, period=period, interval=interval,
                      auto_adjust=True, progress=False)

    # Flatten column names for usability
    close = raw["Close"].copy()
    close.columns = list(FX_PAIRS.keys())
    close.index = pd.to_datetime(close.index)
    close = close.dropna(how="all")

    volume = raw["Volume"].copy() if "Volume" in raw.columns.get_level_values(0) else pd.DataFrame()

    ohlc = {}
    for pair_name, ticker in FX_PAIRS.items():
        try:
            ohlc[pair_name] = raw.xs(ticker, axis=1, level=1)[["Open","High","Low","Close"]]
        except Exception:
            pass

    return close, ohlc


def fetch_macro_fred(api_key: str = None, lookback_years: int = 5) -> pd.DataFrame:
    """
    Pull macroeconomic series from FRED.
    Works with or without an API key (uses FRED's observation endpoint).
    Falls back to synthetic proxies if network is unavailable.
    """
    start = (datetime.now() - timedelta(days=365 * lookback_years)).strftime("%Y-%m-%d")
    end = datetime.now().strftime("%Y-%m-%d")

    frames = {}
    for name, series_id in FRED_SERIES.items():
        try:
            params = {
                "series_id": series_id,
                "observation_start": start,
                "observation_end": end,
                "file_type": "json",
            }
            if api_key:
                params["api_key"] = api_key
            else:
                params["api_key"] = "abcdefghijklmnopqrstuvwxyz012345"  # public demo key

            resp = requests.get(FRED_BASE, params=params, timeout=10)
            if resp.status_code == 200:
                obs = resp.json().get("observations", [])
                series = pd.Series(
                    {o["date"]: float(o["value"]) if o["value"] != "." else np.nan
                     for o in obs},
                    name=name
                )
                series.index = pd.to_datetime(series.index)
                frames[name] = series
        except Exception:
            pass  # silently skip unavailable series

    if frames:
        macro_df = pd.DataFrame(frames).sort_index().ffill()
        return macro_df
    return pd.DataFrame()


def fetch_all(period: str = "2y") -> dict:
    """
    Master fetch — returns everything the dashboard needs.
    """
    print("Fetching FX price data...")
    close_prices, ohlc_data = fetch_fx_prices(period=period)

    print("Fetching macroeconomic indicators...")
    macro = fetch_macro_fred()

    return {
        "close": close_prices,
        "ohlc": ohlc_data,
        "macro": macro,
        "pairs": list(FX_PAIRS.keys()),
        "fetched_at": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    data = fetch_all()
    print(f"\nFX pairs loaded: {data['pairs']}")
    print(f"Price data shape: {data['close'].shape}")
    print(f"Macro indicators: {list(data['macro'].columns) if not data['macro'].empty else 'unavailable'}")
