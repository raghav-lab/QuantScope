"""Application configuration and supported instruments."""

from __future__ import annotations

import os
from pathlib import Path

PUBLIC_DEMO = os.getenv("QUANTSCOPE_MODE", "local").strip().casefold() == "public_demo"
APP_DIR = Path(os.getenv("QUANTSCOPE_HOME", Path.home() / ".quantscope"))
DB_PATH = Path(os.getenv("QUANTSCOPE_DB", APP_DIR / "market_cache.sqlite3"))
CACHE_TTL_HOURS = int(os.getenv("QUANTSCOPE_CACHE_TTL_HOURS", "6"))
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE = 0.0

if PUBLIC_DEMO:
    DEFAULT_TICKERS = {
        "Demo Equity A": "DEMO_EQ_A",
        "Demo Equity B": "DEMO_EQ_B",
        "Demo Equity C": "DEMO_EQ_C",
        "Demo Equity D": "DEMO_EQ_D",
        "Demo Equity E": "DEMO_EQ_E",
        "Demo Equity F": "DEMO_EQ_F",
        "Synthetic Market Index": "DEMO_INDEX",
    }
    BENCHMARK_TICKER = "DEMO_INDEX"
    MIN_DATA_DATE = "2020-01-01"
else:
    DEFAULT_TICKERS = {
        "Reliance Industries": "RELIANCE.NS",
        "Tata Consultancy Services": "TCS.NS",
        "Infosys": "INFY.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
        "State Bank of India": "SBIN.NS",
        "NIFTY 50": "^NSEI",
    }
    BENCHMARK_TICKER = "^NSEI"
    MIN_DATA_DATE = "2000-01-01"

EQUITY_TICKERS = tuple(value for value in DEFAULT_TICKERS.values() if value != BENCHMARK_TICKER)
