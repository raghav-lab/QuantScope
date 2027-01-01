# QuantScope

**A financial market research workbench with a synthetic-only public demo.** QuantScope combines point-in-time market replay, chronological ML evaluation, reliability diagnostics, explainability, portfolio stress tests, timestamped news analysis, and deterministic reports in a modular Python and Streamlit application. Local mode can use yfinance or user imports. Public demo mode generates deterministic synthetic prices in memory and makes no market-provider requests.

The flagship **Market Time Machine** replays raw daily bars with a historical clock. Human orders fill at the next available open, while ML, moving-average, RSI, buy-and-hold, and NIFTY 50 portfolios use only information available at each close. SQLite stores replay inputs, events, and trades so a run can resume and be reproduced.

## Dashboard

![Market Time Machine desktop](docs/screenshots/market-time-machine-desktop.png)

![Market Time Machine mobile](docs/screenshots/market-time-machine-mobile.png)

The app has grouped Overview, Research, Simulation, Portfolio, and Reports navigation. Data-dependent pages show an unavailable state when a provider or licensed input is missing. The screenshots show the replay setup with no provider market history bundled.

## Public demo

The public entrypoint is `public_demo.py`. It runs all 14 dashboard pages against clearly labeled synthetic instruments, disables replay persistence, and keeps uploads in each browser session. It makes no external market-data requests and includes no headlines. This path is ready for Streamlit Community Cloud, but it has not been deployed yet; account and GitHub authorization are still required. See [DEPLOYMENT.md](DEPLOYMENT.md) for the exact setup. A hosted app is public and may be indexed by search engines.

Run the same mode locally:

```bash
streamlit run public_demo.py
```

No secrets or optional ML model downloads are needed for the public demo. The standard local `app.py` path remains provider-enabled and stores local cache/replay data under `~/.quantscope/`.

## Research features

- Historical replay with next-open execution, explicit fees and slippage, dated dividends and splits, cash and share controls, local persistence, deterministic command replay, and strategy comparisons.
- PSI and KS feature drift, calibration and Brier score, matured rolling accuracy/F1, model disagreement, train-fitted volatility regimes, and validation-selected abstention and drift thresholds.
- Lazy optional SHAP attribution with explicit logistic and tree fallbacks, training-only background data, a selectable model view, additive local waterfalls where valid, output units, and additivity checks.
- Historical stress windows, seeded historical/block bootstrap and correlated-normal paths, one-time crash/sector/rate shocks, volatility scaling, liquidity cost, correlation stress, VaR/CVaR, drawdowns, recovery, and loss attribution.
- Timestamped news CSV ingestion, Asia/Kolkata session alignment, duplicate filtering, transparent lexicon sentiment, optional CPU FinBERT, and technical/sentiment/fused chronological experiments. No historical news source is bundled or configured.
- Deterministic PDF and spreadsheet-safe CSV reports assembled only from supplied or computed facts.

## Results already measured

The retained six-stock 2020–2026 experiment contains 10,392 price rows and 19 technical features per symbol. None of the selected ML models exceeded the majority baseline on holdout F1. The moving-average strategy lagged gross buy-and-hold on five of six stocks in that full-window descriptive backtest. Those results are retained as historical evidence; the upgrade does not claim a new untouched market holdout. See [BENCHMARKS.md](BENCHMARKS.md) and [reports/EXPERIMENT.md](reports/EXPERIMENT.md).

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
streamlit run app.py
```

The default data cache and replay database live under `~/.quantscope/`. Set `QUANTSCOPE_DB=/path/to/local.sqlite3` to use another local database. Uploaded OHLCV and news CSVs are limited to 10 MiB; replay CSV fields are `Date,Open,High,Low,Close,Volume` with optional `Dividends,Stock Splits`.

Optional model integrations are lazy:

```bash
python -m pip install -e '.[explainability]'  # SHAP
python -m pip install -e '.[nlp]'             # FinBERT / CPU Transformers
```

## Docker

```bash
docker build -t quantscope .
docker run --rm -p 8501:8501 -v quantscope-data:/root/.quantscope quantscope
```

To run the synthetic demo in Docker, use `docker run --rm -p 8501:8501 -e QUANTSCOPE_ENTRYPOINT=public_demo.py quantscope`.

The container exposes Streamlit on port 8501 and has an HTTP health check at `/_stcore/health`.

## Project guide

- [Architecture and SQLite schema](ARCHITECTURE.md)
- [Methodology and mathematical assumptions](METHODOLOGY.md)
- [Data sources and CSV schemas](DATA_SOURCES.md)
- [Benchmarks and measured results](BENCHMARKS.md)
- [Test report](TEST_REPORT.md)
- [Public deployment steps](DEPLOYMENT.md)
- [Known limitations](LIMITATIONS.md)
- [Interview preparation](INTERVIEW_PREP.md)
- [Resume bullets](RESUME.md)
- [Change log](CHANGELOG.md)

Yahoo Finance access through yfinance is unofficial and described by yfinance as intended for personal use. Review the provider and exchange terms before redistributing data. No raw market rows, licensed headlines, credentials, or local databases are shipped here. QuantScope is for educational research only; it is not investment advice or a trading service.
