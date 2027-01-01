"""Deterministic synthetic OHLCV fixtures used by the public demo only."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256

import numpy as np
import pandas as pd

from quantscope.config import BENCHMARK_TICKER, DEFAULT_TICKERS
from quantscope.data.market_data import MarketData, ReplayMarketData

DEMO_SOURCE = "Synthetic public demo · deterministic generator · not market data"
_FIRST_SESSION = "2020-01-01"
_LAST_SESSION = "2035-12-31"


@lru_cache(maxsize=1)
def _market_factor() -> tuple[pd.DatetimeIndex, np.ndarray]:
    dates = pd.bdate_range(_FIRST_SESSION, _LAST_SESSION, name="Date")
    rng = np.random.default_rng(20270101)
    market = rng.normal(0.00025, 0.010, len(dates))
    regime = np.sin(np.arange(len(dates)) / 115) * 0.00012
    return dates, market + regime


@lru_cache(maxsize=8)
def _synthetic_bars(ticker: str) -> pd.DataFrame:
    if ticker not in {*DEFAULT_TICKERS.values()}:
        raise ValueError(f"Unknown synthetic demo instrument: {ticker}")
    dates, market_returns = _market_factor()
    digest = sha256(ticker.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    beta = 0.65 + digest[8] / 255 * 0.7
    idiosyncratic = rng.normal(0, 0.006 + digest[9] / 255 * 0.006, len(dates))
    drift = (int(digest[10]) / 255 - 0.5) * 0.00025
    returns = beta * market_returns + idiosyncratic + drift
    if ticker == BENCHMARK_TICKER:
        returns = market_returns
        initial = 100.0
    else:
        initial = 75.0 + int(digest[11]) / 255 * 175
    close = initial * np.exp(np.cumsum(returns))
    overnight = rng.normal(0, 0.0025, len(dates))
    open_ = close * (1 + overnight)
    intraday = rng.uniform(0.002, 0.018, len(dates))
    high = np.maximum(open_, close) * (1 + intraday)
    low = np.minimum(open_, close) * (1 - intraday)
    volume_base = 100_000 + int(digest[12]) * 3_000
    volume = volume_base * np.exp(rng.normal(0, 0.25, len(dates)))
    frame = pd.DataFrame({
        "Open": open_, "High": high, "Low": low, "Close": close,
        "Volume": volume,
    }, index=dates)
    frame.index.name = "Date"
    return frame


def synthetic_market_data(ticker: str, start: str | pd.Timestamp,
                          end: str | pd.Timestamp) -> MarketData:
    """Return stable, seeded business-day OHLCV bars for one demo instrument."""
    symbol = ticker.strip().upper()
    begin, finish = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if begin >= finish:
        raise ValueError("Start date must be before end date.")
    source = _synthetic_bars(symbol)
    frame = source.loc[(source.index >= begin) & (source.index <= finish)].copy()
    return MarketData(symbol, frame, DEMO_SOURCE, None, False)


def synthetic_replay_data(ticker: str, start: str | pd.Timestamp,
                          end: str | pd.Timestamp) -> ReplayMarketData:
    """Return synthetic raw replay bars with no corporate actions."""
    market = synthetic_market_data(ticker, start, end)
    frame = market.frame.assign(Dividends=0.0, **{"Stock Splits": 0.0})
    return ReplayMarketData(market.ticker, frame, DEMO_SOURCE, None, False)
