"""Validation and normalization for downloaded and user-imported OHLCV data."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
TICKER_PATTERN = re.compile(r"^[A-Z0-9.^=_&-]{1,25}$")
MAX_MARKET_CSV_BYTES = 10 * 1024 * 1024
MAX_MARKET_CSV_ROWS = 50_000


def validate_ticker(ticker: str) -> str:
    """Normalize an exchange ticker and reject malformed input early."""
    normalized = ticker.strip().upper()
    if not normalized or not TICKER_PATTERN.fullmatch(normalized):
        raise ValueError("Ticker must contain 1–25 letters, digits, or . ^ = _ & - characters.")
    return normalized


def clean_ohlcv(frame: pd.DataFrame, *, adjusted: bool = False) -> pd.DataFrame:
    """Return sorted, unique, finite OHLCV rows with missing prices removed.

    yfinance is requested with auto_adjust=True, so its OHLC fields already
    reflect splits and distributions. CSV files with Adj Close are adjusted
    by scaling the OHLC fields by Adj Close / Close before this function.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("No market rows were supplied.")
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [str(col[0]) for col in data.columns]
    data.columns = [str(c).strip().title() for c in data.columns]
    if "Date" in data.columns:
        data = data.set_index("Date")
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index, errors="coerce", utc=True).tz_convert(None)
    elif data.index.tz is not None:
        data.index = data.index.tz_convert(None)
    data.index = data.index.normalize()
    data.index.name = "Date"

    # Accept an adjusted-close column from a CSV export when present.
    if not adjusted and "Adj Close" in data.columns and "Close" in data.columns:
        factor = pd.to_numeric(data["Adj Close"], errors="coerce") / pd.to_numeric(data["Close"], errors="coerce")
        for column in ("Open", "High", "Low", "Close"):
            if column in data:
                data[column] = pd.to_numeric(data[column], errors="coerce") * factor
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {', '.join(missing)}")
    data = data.loc[~data.index.isna(), list(REQUIRED_COLUMNS)]
    for column in REQUIRED_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data = data[data["Close"] > 0]
    data["Volume"] = data["Volume"].fillna(0).clip(lower=0)
    data = data[~data.index.duplicated(keep="last")].sort_index()
    # Bad/corrupt bars should not silently poison indicators or returns.
    valid_ohlc = (data["High"] >= data[["Open", "Low", "Close"]].max(axis=1)) & (
        data["Low"] <= data[["Open", "High", "Close"]].min(axis=1)
    )
    data = data[valid_ohlc]
    if data.empty:
        raise ValueError("No valid OHLCV rows remain after cleaning.")
    return data.astype({"Volume": "float64"})


def csv_to_ohlcv(contents: bytes, ticker: str | None = None) -> tuple[str, pd.DataFrame]:
    """Parse an uploaded CSV; accepts Date as a column or the first index."""
    if len(contents) > MAX_MARKET_CSV_BYTES:
        raise ValueError("Market CSV exceeds the 10 MiB upload limit.")
    try:
        frame = pd.read_csv(pd.io.common.BytesIO(contents))
    except Exception as exc:
        raise ValueError(f"Could not read CSV: {exc}") from exc
    if len(frame) < 1 or len(frame) > MAX_MARKET_CSV_ROWS:
        raise ValueError("Market CSV must contain between 1 and 50,000 rows.")
    if "Ticker" in frame.columns:
        symbols = frame["Ticker"].dropna().astype(str).str.strip().str.upper().unique()
        if ticker is None:
            if len(symbols) != 1:
                raise ValueError("CSV must contain one ticker or you must enter its ticker.")
            ticker = symbols[0]
        else:
            requested = validate_ticker(ticker)
            frame = frame[frame["Ticker"].astype(str).str.strip().str.upper() == requested]
            if frame.empty:
                raise ValueError(f"No rows for {requested} were found in the CSV.")
            ticker = requested
        frame = frame.drop(columns="Ticker")
    symbol = validate_ticker(ticker or "CSV.IMPORT")
    if "Date" not in frame.columns:
        raise ValueError("CSV needs a Date column and Open, High, Low, Close, Volume fields.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    if frame["Date"].isna().any():
        raise ValueError("Market CSV contains invalid dates.")
    frame = frame.set_index("Date")
    return symbol, clean_ohlcv(frame)
