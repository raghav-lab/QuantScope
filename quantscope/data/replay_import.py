"""Validated import of raw OHLCV data for point-in-time replay."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd

from quantscope.data.preprocessing import validate_ticker

MAX_REPLAY_BYTES = 10 * 1024 * 1024
MAX_REPLAY_ROWS = 50_000
REPLAY_REQUIRED = {"Date", "Open", "High", "Low", "Close", "Volume"}


def import_raw_replay_csv(contents: bytes, ticker: str) -> pd.DataFrame:
    """Load unadjusted bars; optional action columns are `Dividends` and `Stock Splits`.

    A single ticker is supplied by the caller so the file cannot silently mix
    instruments. Date, OHLCV, and action fields are validated before replay.
    """
    if len(contents) > MAX_REPLAY_BYTES:
        raise ValueError("Replay CSV exceeds the 10 MiB upload limit.")
    symbol = validate_ticker(ticker)
    try:
        frame = pd.read_csv(BytesIO(contents))
    except Exception as exc:
        raise ValueError(f"Could not read replay CSV: {exc}") from exc
    missing = REPLAY_REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError(f"Replay CSV is missing columns: {', '.join(sorted(missing))}.")
    if frame.empty or len(frame) > MAX_REPLAY_ROWS:
        raise ValueError("Replay CSV must contain between 1 and 50,000 rows.")
    data = frame.copy()
    dates = pd.to_datetime(data.pop("Date"), errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError("Replay CSV contains invalid dates.")
    data.index = dates.dt.tz_convert(None).dt.normalize()
    data.index.name = "Date"
    for column in ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]:
        if column not in data:
            data[column] = 0.0
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    numeric_columns = [*REPLAY_REQUIRED.difference({"Date"}), "Dividends", "Stock Splits"]
    if data[numeric_columns].isna().any(axis=None):
        raise ValueError("Replay CSV contains missing or nonnumeric OHLCV/action values.")
    if (data[["Open", "High", "Low", "Close"]] <= 0).any(axis=None) or (data["Volume"] < 0).any():
        raise ValueError("OHLC prices must be positive and volume must be nonnegative.")
    if (data["High"] < data[["Open", "Low", "Close"]].max(axis=1)).any() or (
        data["Low"] > data[["Open", "High", "Close"]].min(axis=1)
    ).any():
        raise ValueError("Replay CSV contains invalid OHLC relationships.")
    if (data[["Dividends", "Stock Splits"]] < 0).any(axis=None):
        raise ValueError("Corporate-action values cannot be negative.")
    return data.sort_index().loc[~data.index.duplicated(keep="last")]
