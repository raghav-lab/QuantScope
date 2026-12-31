"""Causal, close-of-session strategy signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantscope.analytics.indicators import rsi
from quantscope.ml.pipeline import make_dataset


def moving_average_crossover(bars: pd.DataFrame, short: int = 20, long: int = 50) -> pd.Series:
    """Long when the short average is above the long average at today's close."""
    if short < 2 or long <= short:
        raise ValueError("Moving-average windows must satisfy 2 <= short < long.")
    close = bars["Close"]
    fast, slow = close.rolling(short).mean(), close.rolling(long).mean()
    signal = pd.Series(np.where(fast > slow, 1.0, 0.0), index=bars.index)
    return signal.where(fast.notna() & slow.notna(), 0.0).rename("signal")


def rsi_mean_reversion(
    bars: pd.DataFrame, window: int = 14, oversold: float = 30, overbought: float = 70,
) -> pd.Series:
    """Enter below oversold and hold until RSI crosses the overbought exit level."""
    if window < 2 or not 0 < oversold < overbought < 100:
        raise ValueError("Require window >= 2 and 0 < oversold < overbought < 100.")
    values = rsi(bars["Close"], window)
    position = 0.0
    signals = []
    for value in values:
        if pd.notna(value):
            if value <= oversold:
                position = 1.0
            elif value >= overbought:
                position = 0.0
        signals.append(position)
    return pd.Series(signals, index=bars.index, name="signal")


def momentum_strategy(bars: pd.DataFrame, lookback: int = 20, long_only: bool = True) -> pd.Series:
    """Follow trailing lookback momentum; optional short exposure when negative."""
    if lookback < 2:
        raise ValueError("Momentum lookback must be at least 2.")
    momentum = bars["Close"].pct_change(lookback)
    values = np.where(momentum > 0, 1.0, 0.0) if long_only else np.sign(momentum.fillna(0))
    return pd.Series(values, index=bars.index, name="signal")


def buy_and_hold(bars: pd.DataFrame) -> pd.Series:
    """Constant long exposure after the first available close."""
    return pd.Series(1.0, index=bars.index, name="signal")


def walk_forward_ml_signal(
    bars: pd.DataFrame, *, refit_every: int = 20, min_train: int = 252, threshold: float = .5,
    seed: int = 17,
) -> pd.Series:
    """Fit only on labels known by each close and emit long/flat probabilities.

    Refits are expanding-window and intentionally slow for transparency. At
    close t, a training label through t-1 is known; no future price is included.
    The returned close-t signal executes at the next session's opening price.
    """
    from quantscope.ml.pipeline import _models, _positive_probability

    if refit_every < 1 or min_train < 50 or not 0 < threshold < 1:
        raise ValueError("Invalid ML refit cadence, training size, or probability threshold.")
    features, target = make_dataset(bars)
    signal = pd.Series(0.0, index=bars.index, name="signal")
    model = None
    last_fit = -refit_every
    for i, date in enumerate(bars.index):
        if date not in features.index:
            continue
        row_number = features.index.get_loc(date)
        # This target at row_number-1 is known at today's close, hence safe.
        if row_number - last_fit >= refit_every or model is None:
            train_end = row_number
            if train_end < min_train:
                continue
            x_train, y_train = features.iloc[:train_end], target.iloc[:train_end]
            if y_train.nunique() < 2:
                continue
            model = _models(seed)["Logistic Regression"]
            model.fit(x_train, y_train)
            last_fit = row_number
        if model is not None:
            p_up = float(_positive_probability(model, features.loc[[date]])[0])
            signal.loc[date] = float(p_up >= threshold)
    return signal
