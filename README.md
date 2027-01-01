# QuantScope

**A financial market research workbench with a synthetic-only public demo.** QuantScope combines point-in-time market replay, chronological ML evaluation, reliability diagnostics, explainability, portfolio stress tests, timestamped news analysis, and deterministic reports in a modular Python and Streamlit application. Local mode can use yfinance or user imports. Public demo mode generates deterministic synthetic prices in memory and makes no market-provider requests.

The flagship **Market Time Machine** replays raw daily bars with a historical clock. Human orders fill at the next available open, while ML, moving-average, RSI, buy-and-hold, and NIFTY 50 portfolios use only information available at each close. SQLite stores replay inputs, events, and trades so a run can resume and be reproduced.

## Dashboard

The redesign opens on a dashboard with a short product explanation, truthful empty portfolio metrics, a guided tour, and direct links to the flagship tools. A Beginner / Advanced switch changes the amount of terminology and configuration shown while keeping the same calculations and session state.

![QuantScope redesigned dashboard](docs/screenshots/ui-redesign-after/dashboard-1440.png)

The persistent sidebar groups all 16 destinations under Overview, AI Research, Simulations, Portfolio & Risk, and Resources. The first visit to Market Time Machine offers a one-click Quick Start using ₹5,00,000, three practice stocks, a generated benchmark, and two years of sessions. Custom settings remain available in an expander.

![Market Time Machine Quick Start](docs/screenshots/ui-redesign-after/time-machine-1440.png)

After starting, the simulator shows cash, portfolio value, P&L, return, price and performance charts, next-session order estimates, pending-order status, holdings, and a strategy leaderboard. No orders are sent to a broker.

![Human versus AI session comparison](docs/screenshots/ui-redesign-after/human-vs-ai-active-1440.png)

The glossary links terms to the corresponding working page. Data-dependent local pages keep controls beside the analysis that uses them; missing permitted inputs remain unavailable instead of being filled with sample results.

### Existing hosted demo

[Open the existing public demo](https://quantscope-zd3eahndvrghdamlyevuzm.streamlit.app/) · **Anonymous deployment verification is blocked by Streamlit sign-in**. The public entrypoint remains `public_demo.py`; it uses seeded generated prices, does not request provider data, and does not include headlines. Replay state and uploaded CSV content stay in temporary app memory under a random session URL and survive refresh while that worker runs. Sessions expire after six inactive hours or a worker restart. Sharing that URL shares the replay; do not upload sensitive files. See [deployment steps](DEPLOYMENT.md) to authorize and make the existing app public without changing its URL.

## Public demo

The public entrypoint is `public_demo.py`. It runs all 16 dashboard pages against clearly labeled synthetic instruments, disables database replay persistence, and keeps replay state and uploads in temporary process memory under a random session URL. The state survives refresh while that worker runs; sessions expire after six inactive hours or a worker restart. Sharing the URL shares the replay. Do not upload sensitive files. It makes no market-data provider requests and includes no headlines. Local mode supports permitted historical provider data and user-supplied files. See [DEPLOYMENT.md](DEPLOYMENT.md) for deployment details. A hosted app is public and may be indexed by search engines.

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

## Browser verification

Install Playwright in the local virtual environment, start the public demo, and run the optional browser sweep:

```bash
python -m pip install playwright
playwright install chromium
streamlit run public_demo.py
python scripts/ui_smoke.py --base-url http://127.0.0.1:8501
```

The sweep checks all 16 direct routes at the eight requested desktop, tablet, and mobile sizes, then exercises onboarding, mode switching, session refresh and isolation, a pending virtual order and fill, backtesting, stress simulation, downloads, and mobile navigation. Updated screenshots are in `docs/screenshots/ui-redesign-after/`.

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
