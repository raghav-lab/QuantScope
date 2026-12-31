"""Application configuration and supported instruments."""

from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(os.getenv("QUANTSCOPE_HOME", Path.home() / ".quantscope"))
DB_PATH = Path(os.getenv("QUANTSCOPE_DB", APP_DIR / "market_cache.sqlite3"))
CACHE_TTL_HOURS = int(os.getenv("QUANTSCOPE_CACHE_TTL_HOURS", "6"))
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE = 0.0

DEFAULT_TICKERS = {
    "Reliance Industries": "RELIANCE.NS",
    "Tata Consultancy Services": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India": "SBIN.NS",
    "NIFTY 50": "^NSEI",
}
