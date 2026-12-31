"""Causal technical indicators used as descriptive features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-style RSI using exponentially smoothed average gains and losses."""
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    ratio = gain / loss.replace(0, np.nan)
    result = 100 - (100 / (1 + ratio))
    result = result.mask((loss == 0) & (gain > 0), 100)
    result = result.mask((loss == 0) & (gain == 0), 50)
    return result


def technical_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Create features from prices and volume known at each row's close."""
    close = bars["Close"].astype(float)
    volume = bars["Volume"].astype(float)
    ret = close.pct_change()
    ma5, ma10, ma20, ma50 = (close.rolling(w).mean() for w in (5, 10, 20, 50))
    ema12, ema26 = close.ewm(span=12, min_periods=12, adjust=False).mean(), close.ewm(
        span=26, min_periods=26, adjust=False
    ).mean()
    macd = ema12 - ema26
    mid = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    features = pd.DataFrame(index=bars.index)
    features["return_1d"] = ret
    for lag in (1, 2, 3, 5, 10):
        features[f"return_lag_{lag}"] = ret.shift(lag)
    features["ma5_gap"] = close / ma5 - 1
    features["ma10_gap"] = close / ma10 - 1
    features["ma20_gap"] = close / ma20 - 1
    features["ma50_gap"] = close / ma50 - 1
    features["rsi14"] = rsi(close, 14) / 100
    features["macd_pct"] = macd / close
    features["macd_signal_pct"] = (macd - macd.ewm(span=9, min_periods=9, adjust=False).mean()) / close
    features["bollinger_z"] = (close - mid) / std.replace(0, np.nan)
    features["bollinger_width"] = 4 * std / mid
    features["volatility_20d"] = ret.rolling(20).std(ddof=1) * np.sqrt(252)
    features["momentum_20d"] = close.pct_change(20)
    features["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    features["volume_z20"] = (volume - volume.rolling(20).mean()) / volume.rolling(20).std(ddof=0)
    return features.replace([np.inf, -np.inf], np.nan)
