"""
models.py
---------
Machine learning and statistical forecasting models.
Includes: ARIMA directional forecasting, Random Forest feature model,
Monte Carlo simulation, and regime-conditioned signal generation.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def build_features(price_series: pd.Series) -> pd.DataFrame:
    """
    Build a rich feature set from raw price data.
    These features feed the directional classification models.
    """
    s = price_series.copy()
    df = pd.DataFrame(index=s.index)

    # Returns at multiple horizons
    for lag in [1, 2, 3, 5, 10, 20]:
        df[f"ret_{lag}d"] = s.pct_change(lag)

    # Momentum vs moving averages
    for window in [5, 10, 20, 50, 100]:
        ma = s.rolling(window).mean()
        df[f"price_vs_ma{window}"] = (s - ma) / ma

    # Volatility features
    df["rolling_vol_5"]  = s.pct_change().rolling(5).std()
    df["rolling_vol_20"] = s.pct_change().rolling(20).std()
    df["vol_ratio"]      = df["rolling_vol_5"] / df["rolling_vol_20"].replace(0, np.nan)

    # RSI
    delta = s.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_g = gain.ewm(com=13, min_periods=14).mean()
    avg_l = loss.ewm(com=13, min_periods=14).mean()
    rs = avg_g / avg_l.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi_zscore"] = (df["rsi"] - df["rsi"].rolling(60).mean()) / df["rsi"].rolling(60).std()

    # Bollinger Band position
    ma20  = s.rolling(20).mean()
    std20 = s.rolling(20).std()
    df["bb_pct_b"] = (s - (ma20 - 2 * std20)) / (4 * std20).replace(0, np.nan)

    # MACD signal
    ema12 = s.ewm(span=12, adjust=False).mean()
    ema26 = s.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    df["macd_norm"] = macd / s  # normalized by price level

    # Mean reversion z-score
    df["zscore_20"]  = (s - s.rolling(20).mean()) / s.rolling(20).std()
    df["zscore_60"]  = (s - s.rolling(60).mean()) / s.rolling(60).std()

    # High-low range features
    df["range_5d"]  = (s.rolling(5).max() - s.rolling(5).min()) / s
    df["range_20d"] = (s.rolling(20).max() - s.rolling(20).min()) / s

    return df.dropna()


def build_target(price_series: pd.Series, forward_days: int = 5,
                 threshold_pct: float = 0.001) -> pd.Series:
    """
    Three-class directional target:
      1 = bullish  (return > +threshold)
     -1 = bearish  (return < -threshold)
      0 = neutral
    """
    fwd_return = price_series.shift(-forward_days) / price_series - 1
    target = pd.cut(fwd_return,
                    bins=[-np.inf, -threshold_pct, threshold_pct, np.inf],
                    labels=[-1, 0, 1]).astype(float)
    return target


# ══════════════════════════════════════════════════════════════════════════════
# RANDOM FOREST DIRECTIONAL MODEL
# ══════════════════════════════════════════════════════════════════════════════

class FXDirectionalModel:
    """
    Gradient Boosting classifier predicting 5-day directional bias.
    Uses time-series cross-validation to prevent lookahead bias.
    """

    def __init__(self, forward_days: int = 5, n_splits: int = 5):
        self.forward_days = forward_days
        self.n_splits     = n_splits
        self.model        = None
        self.scaler       = StandardScaler()
        self.feature_cols = None
        self.cv_scores    = []
        self.feature_importances_ = None

    def fit(self, price_series: pd.Series) -> dict:
        features = build_features(price_series)
        target   = build_target(price_series, self.forward_days)

        # Align
        aligned = features.join(target.rename("target")).dropna()
        # Remove last forward_days rows (no valid target)
        aligned = aligned.iloc[:-self.forward_days]

        X = aligned.drop("target", axis=1)
        y = aligned["target"]

        self.feature_cols = X.columns.tolist()

        # Time-series cross validation
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        scores = []
        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            X_tr_s  = self.scaler.fit_transform(X_tr)
            X_val_s = self.scaler.transform(X_val)

            clf = GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42
            )
            clf.fit(X_tr_s, y_tr)
            pred = clf.predict(X_val_s)
            scores.append(accuracy_score(y_val, pred))

        self.cv_scores = scores

        # Final model on all data
        X_scaled = self.scaler.fit_transform(X)
        self.model = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        )
        self.model.fit(X_scaled, y)

        self.feature_importances_ = pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols
        ).sort_values(ascending=False)

        return {
            "cv_accuracy_mean": round(np.mean(scores), 4),
            "cv_accuracy_std":  round(np.std(scores), 4),
            "cv_scores":        [round(s, 4) for s in scores],
            "n_features":       len(self.feature_cols),
        }

    def predict_latest(self, price_series: pd.Series) -> dict:
        """Return directional signal for the most recent observation."""
        if self.model is None:
            raise ValueError("Model not fitted. Call .fit() first.")

        features = build_features(price_series)
        latest   = features.iloc[[-1]][self.feature_cols]
        latest_s = self.scaler.transform(latest)

        label    = int(self.model.predict(latest_s)[0])
        proba    = self.model.predict_proba(latest_s)[0]
        classes  = list(self.model.classes_)

        label_map = {1: "Bullish", 0: "Neutral", -1: "Bearish"}
        proba_map = {label_map.get(int(c), str(c)): round(p, 4)
                     for c, p in zip(classes, proba)}

        return {
            "signal":       label_map.get(label, "Unknown"),
            "confidence":   round(max(proba), 4),
            "probabilities": proba_map,
        }


# ══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

def monte_carlo_simulation(price_series: pd.Series,
                            n_simulations: int = 1000,
                            forecast_days: int = 30,
                            confidence_levels: list = [0.05, 0.25, 0.75, 0.95]
                            ) -> dict:
    """
    Geometric Brownian Motion Monte Carlo for price path simulation.
    Returns percentile bands and summary statistics.
    """
    returns = price_series.pct_change().dropna()
    mu      = returns.mean()
    sigma   = returns.std()
    S0      = price_series.iloc[-1]

    np.random.seed(42)
    dt   = 1  # daily steps
    paths = np.zeros((forecast_days, n_simulations))

    for sim in range(n_simulations):
        prices = [S0]
        for _ in range(forecast_days - 1):
            shock  = np.random.normal(0, 1)
            ret    = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * shock
            prices.append(prices[-1] * np.exp(ret))
        paths[:, sim] = prices

    percentiles = {f"p{int(cl*100)}": paths[-1, :].tolist()
                   for cl in confidence_levels}

    path_df = pd.DataFrame(
        {f"p{int(cl*100)}": np.percentile(paths, cl * 100, axis=1)
         for cl in confidence_levels},
        index=range(forecast_days)
    )
    path_df["median"] = np.median(paths, axis=1)

    return {
        "paths_df":        path_df,
        "final_median":    round(float(np.median(paths[-1, :])), 6),
        "final_mean":      round(float(np.mean(paths[-1, :])), 6),
        "pct5":            round(float(np.percentile(paths[-1, :], 5)), 6),
        "pct95":           round(float(np.percentile(paths[-1, :], 95)), 6),
        "prob_above_spot": round(float(np.mean(paths[-1, :] > S0)), 4),
        "current_price":   round(float(S0), 6),
        "n_simulations":   n_simulations,
        "forecast_days":   forecast_days,
    }


# ══════════════════════════════════════════════════════════════════════════════
# BATCH MODEL RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_all_models(close_prices: pd.DataFrame) -> dict:
    """Fit and predict for every FX pair. Returns consolidated results."""
    results = {}
    for pair in close_prices.columns:
        series = close_prices[pair].dropna()
        if len(series) < 150:
            continue
        try:
            mdl = FXDirectionalModel(forward_days=5)
            fit_stats = mdl.fit(series)
            signal    = mdl.predict_latest(series)
            mc        = monte_carlo_simulation(series, n_simulations=500, forecast_days=30)

            results[pair] = {
                "model_stats":   fit_stats,
                "signal":        signal,
                "monte_carlo":   mc,
                "top_features":  mdl.feature_importances_.head(10).to_dict()
                    if mdl.feature_importances_ is not None else {},
            }
        except Exception as e:
            results[pair] = {"error": str(e)}

    return results
