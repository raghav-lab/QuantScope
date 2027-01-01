import sys
import types

import numpy as np
import pandas as pd
import pytest

from quantscope.data.database import MarketCache
from quantscope.data.market_data import get_market_data, get_replay_market_data, import_csv_data
from quantscope.data.preprocessing import clean_ohlcv, csv_to_ohlcv, validate_ticker


def test_ticker_validation():
    assert validate_ticker(" reliance.ns ") == "RELIANCE.NS"
    assert validate_ticker("M&M.NS") == "M&M.NS"
    for value in ("", "REL IANCE", "../../secret", "X" * 26):
        with pytest.raises(ValueError):
            validate_ticker(value)


def test_clean_missing_duplicate_and_invalid_bars():
    dates = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"])
    frame = pd.DataFrame({"Open": [10, 11, 12, 13], "High": [12, 13, 10, 15],
                          "Low": [9, 10, 11, 12], "Close": [11, 12, 12.5, np.nan],
                          "Volume": [100, 110, 120, 130]}, index=dates)
    cleaned = clean_ohlcv(frame)
    assert list(cleaned.index) == [pd.Timestamp("2024-01-02")]
    assert cleaned.iloc[0].Close == 12


def test_csv_adjusted_close_and_validation():
    csv = b"Date,Open,High,Low,Close,Adj Close,Volume\n2024-01-02,10,12,9,11,5.5,100\n"
    imported = import_csv_data(csv, "TCS.NS")
    assert imported.ticker == "TCS.NS"
    assert imported.frame.iloc[0].Close == 5.5
    multi = b"Ticker,Date,Open,High,Low,Close,Volume\nA.NS,2024-01-02,10,12,9,11,100\nB.NS,2024-01-02,20,22,19,21,200\n"
    selected = import_csv_data(multi, "B.NS")
    assert selected.frame.iloc[0].Close == 21
    with pytest.raises(ValueError, match="No rows"):
        import_csv_data(multi, "TCS.NS")
    with pytest.raises(ValueError):
        import_csv_data(b"date,close\n2024-01-02,2\n")


def test_csv_market_upload_rejects_bad_dates_and_oversized_inputs():
    with pytest.raises(ValueError, match="invalid dates"):
        csv_to_ohlcv(b"Date,Open,High,Low,Close,Volume\nnot-a-date,1,1,1,1,1\n")
    with pytest.raises(ValueError, match="10 MiB"):
        csv_to_ohlcv(b"x" * (10 * 1024 * 1024 + 1))


def test_sqlite_roundtrip_and_provider_cache(tmp_path, monkeypatch):
    index = pd.bdate_range("2024-01-02", periods=4)
    sample = pd.DataFrame({"Open": [10, 11, 12, 13], "High": [11, 12, 13, 14],
                           "Low": [9, 10, 11, 12], "Close": [10.5, 11.5, 12.5, 13.5],
                           "Volume": [100, 110, 120, 130]}, index=index)
    calls = []
    fake = types.SimpleNamespace(download=lambda *args, **kwargs: (calls.append(args) or sample))
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    cache = MarketCache(tmp_path / "cache.sqlite")
    first = get_market_data("TCS.NS", index[0], index[-1], cache=cache)
    second = get_market_data("TCS.NS", index[0], index[-1], cache=cache)
    assert first.source.startswith("Yahoo")
    assert second.source == "SQLite cache"
    assert len(calls) == 1
    assert np.allclose(second.frame.to_numpy(), first.frame.to_numpy())


def test_empty_provider_and_stale_cache_fallback(tmp_path, monkeypatch):
    fake = types.SimpleNamespace(download=lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    cache = MarketCache(tmp_path / "cache.sqlite")
    start = pd.Timestamp("2024-01-02")
    end = pd.Timestamp("2024-01-03")
    with pytest.raises(ValueError, match="No market data"):
        get_market_data("UNKNOWN.NS", start, end, cache=cache)


def test_replay_provider_uses_raw_prices_actions_and_sqlite_cache(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=3)
    columns = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Adj Close", "Volume",
                                           "Dividends", "Stock Splits"], ["TCS.NS"]])
    values = np.array([[100, 102, 99, 101, 50, 1000, 0, 0],
                       [101, 103, 100, 102, 51, 1100, 0, 0],
                       [51, 52, 50, 51, 51, 2200, 0, 2]], dtype=float)
    source = pd.DataFrame(values, index=dates, columns=columns)
    calls = []
    fake = types.SimpleNamespace(download=lambda *args, **kwargs: (calls.append(kwargs) or source))
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    cache = MarketCache(tmp_path / "replay.sqlite3")
    first = get_replay_market_data("TCS.NS", dates[0], dates[-1], cache=cache)
    second = get_replay_market_data("TCS.NS", dates[0], dates[-1], cache=cache)
    assert first.frame.Close.tolist() == [101, 102, 51]
    assert first.frame["Stock Splits"].iloc[-1] == 2
    assert first.frame["Dividends"].sum() == 0
    assert calls[0]["auto_adjust"] is False and calls[0]["actions"] is True
    assert second.source == "SQLite raw replay cache"
    assert len(calls) == 1
