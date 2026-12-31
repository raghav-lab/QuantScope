# QuantScope — Indian Equity Analytics and Virtual Strategy Research

**Technology:** Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, SQLite, yfinance, SciPy, Pytest

## Concise ATS-friendly bullets

- Built a modular Python financial analytics platform and measured a six-stock experiment across 10,392 daily observations, 19 technical features, and 10,080 usable feature rows; the final holdout showed no selected model beating the majority baseline on F1.
- Developed a leakage-aware next-session direction modeling pipeline comparing Logistic Regression, Random Forest, Gradient Boosting, and a majority baseline with purged chronological splits, walk-forward validation, and a separate holdout test; selected-model accuracy was 42.3%–53.0% in the measured run.

## Detailed technical bullets

- Implemented a data pipeline for seven common Indian symbols and custom tickers using yfinance auto-adjusted OHLCV bars, validation, missing and duplicate handling, six-hour SQLite caching, freshness labels, CSV import, and explicit provider failure states.
- Engineered trailing moving-average, RSI, MACD, Bollinger, volatility, momentum, lagged-return, and volume features; evaluated four model baselines with training-only preprocessing, split-boundary purges, validation-based selection, and final holdout metrics.
- Built a virtual next-open backtesting engine with moving-average, RSI mean-reversion, momentum, expanding-window ML, and buy-and-hold signals; measured transaction cost and slippage effects, equity, P&L, trade outcomes, drawdown, and risk-adjusted results.

  In the 2020–2026 local experiment, the 20/50 moving-average strategy lagged gross buy-and-hold on five of six stocks after configured costs; it did not establish a reliable trading edge.

## Measured project results

Project-specific experiment measurements are recorded in [`reports/experiment_summary.json`](reports/experiment_summary.json). The SQLite timing comparison was one local run and should not be treated as a general performance guarantee.
