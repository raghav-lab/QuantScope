"""Adjusted historical market data retrieval with SQLite caching and CSV fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pandas as pd

from quantscope.config import CACHE_TTL_HOURS, DB_PATH, PUBLIC_DEMO
from quantscope.data.database import MarketCache
from quantscope.data.preprocessing import clean_ohlcv, validate_ticker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MarketData:
    ticker: str
    frame: pd.DataFrame
    source: str
    fetched_at: datetime | None
    stale: bool


@dataclass(frozen=True)
class ReplayMarketData:
    """Raw prices and effective-date corporate actions for historical replay."""

    ticker: str
    frame: pd.DataFrame
    source: str
    fetched_at: datetime | None
    stale: bool


def get_active_market_data(
    ticker: str, start: str | datetime, end: str | datetime, *, force_refresh: bool = False,
) -> MarketData:
    """Use only generated bars in public demo mode; otherwise use local/provider data."""
    if PUBLIC_DEMO:
        from quantscope.data.demo import synthetic_market_data

        return synthetic_market_data(ticker, start, end)
    return get_market_data(ticker, start, end, force_refresh=force_refresh)


def get_active_replay_market_data(
    ticker: str, start: str | datetime, end: str | datetime, *, force_refresh: bool = False,
) -> ReplayMarketData:
    """Select the demo fixture or normal raw market-data path for replay."""
    if PUBLIC_DEMO:
        from quantscope.data.demo import synthetic_replay_data

        return synthetic_replay_data(ticker, start, end)
    return get_replay_market_data(ticker, start, end, force_refresh=force_refresh)


def get_market_data(
    ticker: str, start: str | datetime, end: str | datetime, *,
    cache: MarketCache | None = None, force_refresh: bool = False,
) -> MarketData:
    """Load adjusted daily bars from cache or Yahoo Finance.

    `start` and `end` are inclusive to callers; yfinance uses an exclusive end.
    Cached bars are served only when the entire interval has rows and is fresh.
    """
    symbol = validate_ticker(ticker)
    start_date, end_date = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if start_date >= end_date:
        raise ValueError("Start date must be before end date.")
    cache = cache or MarketCache(DB_PATH)
    cached, fetched_at = cache.get(symbol, start_date.isoformat(), end_date.isoformat())
    now = datetime.now(UTC)
    fresh = fetched_at is not None and now - fetched_at <= timedelta(hours=CACHE_TTL_HOURS)
    if not force_refresh and fresh and not cached.empty:
        return MarketData(symbol, clean_ohlcv(cached, adjusted=True), "SQLite cache", fetched_at, False)
    try:
        import yfinance as yf

        downloaded = yf.download(
            symbol, start=start_date.isoformat(),
            end=(end_date + timedelta(days=1)).isoformat(),
            auto_adjust=True, actions=False, progress=False, threads=False, timeout=20,
        )
    except Exception as exc:
        logger.warning("Market data download failed for %s: %s", symbol, exc)
        if not cached.empty:
            return MarketData(symbol, clean_ohlcv(cached, adjusted=True), "stale SQLite cache", fetched_at, True)
        raise RuntimeError(f"Could not retrieve {symbol} from Yahoo Finance: {exc}") from exc
    if downloaded is None or downloaded.empty:
        if not cached.empty:
            return MarketData(symbol, clean_ohlcv(cached, adjusted=True), "stale SQLite cache", fetched_at, True)
        raise ValueError(f"No market data returned for {symbol}. Check the ticker and date range.")
    try:
        cleaned = clean_ohlcv(downloaded, adjusted=True)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Yahoo Finance returned unusable data for {symbol}: {exc}") from exc
    cache.put(symbol, cleaned)
    return MarketData(symbol, cleaned, "Yahoo Finance (auto-adjusted)", now, False)


def import_csv_data(contents: bytes, ticker: str | None = None) -> MarketData:
    """Normalize a user-supplied adjusted-price CSV, without claiming provider data."""
    from quantscope.data.preprocessing import csv_to_ohlcv

    symbol, frame = csv_to_ohlcv(contents, ticker)
    return MarketData(symbol, frame, "User CSV", None, False)


def get_replay_market_data(
    ticker: str, start: str | datetime, end: str | datetime, *,
    cache: MarketCache | None = None, force_refresh: bool = False,
) -> ReplayMarketData:
    """Load *unadjusted* bars and corporate actions for event-driven replay.

    Retrospectively adjusted OHLC can encode later distributions and splits in
    earlier prices. Replay therefore uses raw OHLC, then applies split ratios
    and cash dividends on their recorded effective dates inside the ledger.
    """
    symbol = validate_ticker(ticker)
    start_date, end_date = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if start_date >= end_date:
        raise ValueError("Start date must be before end date.")
    cache = cache or MarketCache(DB_PATH)
    cached, fetched_at = cache.get_raw(symbol, start_date.isoformat(), end_date.isoformat())
    now = datetime.now(UTC)
    fresh = fetched_at is not None and now - fetched_at <= timedelta(hours=CACHE_TTL_HOURS)
    if not force_refresh and fresh and not cached.empty:
        return ReplayMarketData(symbol, cached, "SQLite raw replay cache", fetched_at, False)

    try:
        import yfinance as yf

        downloaded = yf.download(
            symbol, start=start_date.isoformat(),
            end=(end_date + timedelta(days=1)).isoformat(),
            auto_adjust=False, actions=True, progress=False, threads=False, timeout=20,
        )
    except Exception as exc:
        logger.warning("Raw replay data download failed for %s: %s", symbol, exc)
        if not cached.empty:
            return ReplayMarketData(symbol, cached, "stale SQLite raw replay cache", fetched_at, True)
        raise RuntimeError(f"Could not retrieve raw replay data for {symbol}: {exc}") from exc
    if downloaded is None or downloaded.empty:
        if not cached.empty:
            return ReplayMarketData(symbol, cached, "stale SQLite raw replay cache", fetched_at, True)
        raise ValueError(f"No replay bars returned for {symbol}. Check ticker and date range.")

    flat = _flatten_provider_columns(downloaded)
    required_actions = {"Dividends": 0.0, "Stock Splits": 0.0}
    action_frame = pd.DataFrame(index=flat.index)
    for column, default in required_actions.items():
        action_frame[column] = pd.to_numeric(flat[column], errors="coerce").fillna(default) if column in flat else default
    price_frame = clean_ohlcv(flat, adjusted=True)
    action_frame.index = pd.to_datetime(action_frame.index, errors="coerce")
    if action_frame.index.tz is not None:
        action_frame.index = action_frame.index.tz_convert(None)
    action_frame.index = action_frame.index.normalize()
    result = price_frame.join(action_frame.reindex(price_frame.index).fillna(0.0))
    result["Stock Splits"] = result["Stock Splits"].clip(lower=0)
    cache.put_raw(symbol, result)
    return ReplayMarketData(symbol, result, "Yahoo Finance (raw OHLC + actions)", now, False)


def _flatten_provider_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance's single-symbol MultiIndex across its known layouts."""
    result = frame.copy()
    if isinstance(result.columns, pd.MultiIndex):
        known = {"Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"}
        names = []
        for column in result.columns:
            parts = [str(part) for part in column]
            names.append(next((part for part in parts if part in known), parts[0]))
        result.columns = names
    else:
        result.columns = [str(column).strip() for column in result.columns]
    return result.loc[:, ~pd.Index(result.columns).duplicated(keep="first")]
