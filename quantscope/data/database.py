"""SQLite storage for cached OHLCV values and freshness metadata."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


class MarketCache:
    """Small per-user SQLite cache; downloaded market rows stay local."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS bars (
                ticker TEXT NOT NULL, date TEXT NOT NULL, open REAL NOT NULL,
                high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
                volume REAL NOT NULL, fetched_at TEXT NOT NULL,
                PRIMARY KEY (ticker, date))""")
            connection.execute("""CREATE TABLE IF NOT EXISTS raw_bars (
                ticker TEXT NOT NULL, date TEXT NOT NULL, open REAL NOT NULL,
                high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
                volume REAL NOT NULL, dividend REAL NOT NULL DEFAULT 0,
                split REAL NOT NULL DEFAULT 0, fetched_at TEXT NOT NULL,
                PRIMARY KEY (ticker, date))""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=20)

    def get(self, ticker: str, start: str, end: str) -> tuple[pd.DataFrame, datetime | None]:
        with self._connect() as connection:
            rows = pd.read_sql_query(
                "SELECT date, open, high, low, close, volume, fetched_at FROM bars "
                "WHERE ticker=? AND date>=? AND date<=? ORDER BY date",
                connection, params=(ticker, start, end),
            )
        if rows.empty:
            return pd.DataFrame(), None
        fetched = pd.to_datetime(rows["fetched_at"], utc=True).max().to_pydatetime()
        frame = rows.set_index("date").drop(columns="fetched_at")
        frame.index = pd.to_datetime(frame.index)
        frame.index.name = "Date"
        frame.columns = ["Open", "High", "Low", "Close", "Volume"]
        return frame, fetched

    def put(self, ticker: str, frame: pd.DataFrame) -> None:
        fetched = datetime.now(UTC).isoformat()
        rows = [
            (ticker, index.strftime("%Y-%m-%d"), float(row.Open), float(row.High),
             float(row.Low), float(row.Close), float(row.Volume), fetched)
            for index, row in frame.iterrows()
        ]
        with self._connect() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
            )

    def get_raw(self, ticker: str, start: str, end: str) -> tuple[pd.DataFrame, datetime | None]:
        """Read unadjusted OHLCV and dated split/dividend events."""
        with self._connect() as connection:
            rows = pd.read_sql_query(
                "SELECT date, open, high, low, close, volume, dividend, split, fetched_at "
                "FROM raw_bars WHERE ticker=? AND date>=? AND date<=? ORDER BY date",
                connection, params=(ticker, start, end),
            )
        if rows.empty:
            return pd.DataFrame(), None
        fetched = pd.to_datetime(rows["fetched_at"], utc=True).max().to_pydatetime()
        frame = rows.set_index("date").drop(columns="fetched_at")
        frame.index = pd.to_datetime(frame.index)
        frame.index.name = "Date"
        frame.columns = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]
        return frame, fetched

    def put_raw(self, ticker: str, frame: pd.DataFrame) -> None:
        """Persist unadjusted daily bars with corporate actions at their ex-date."""
        fetched = datetime.now(UTC).isoformat()
        rows = [
            (ticker, index.strftime("%Y-%m-%d"), float(row["Open"]), float(row["High"]),
             float(row["Low"]), float(row["Close"]), float(row["Volume"]),
             float(row["Dividends"]), float(row["Stock Splits"]), fetched)
            for index, row in frame.iterrows()
        ]
        with self._connect() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO raw_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )


def cache_path_default() -> Path:
    """Return configured user cache location without importing dashboard code."""
    from quantscope.config import DB_PATH

    return DB_PATH
