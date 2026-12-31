# QuantScope

**Indian equity market analytics, chronological machine learning experiments, and virtual strategy backtesting.**

QuantScope is a Python and Streamlit research application for examining adjusted historical prices, measuring portfolio risk, and testing whether simple signals have held up out of sample. It was built as an engineering project for financial analytics and algorithmic trading interviews. It is not a trading product.

## Why this project

Price charts alone do not show whether an apparent pattern survives costs, chronological validation, and comparison with a passive benchmark. QuantScope puts data cleaning, financial formulas, model evaluation, portfolio calculations, and next-session execution assumptions in one reviewable codebase.

## Dashboard

The application has seven working pages: Market Overview, Stock Analysis, Machine Learning Lab, Strategy Backtesting, Portfolio Optimizer, Risk Analytics, and Reports & Methodology. It uses a dark navy canvas with teal accents and interactive Plotly charts.

This screenshot shows the rendered Reports & Methodology page. Screenshots containing provider market history are kept as local inspection artifacts and are not committed with the public repository. No historical price series is bundled.

![QuantScope methodology page](docs/screenshots/methodology.png)

## Features

- Adjusted daily OHLCV retrieval through yfinance for RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, ICICIBANK.NS, SBIN.NS, `^NSEI`, and a validated custom ticker.
- SQLite cache with a six-hour default freshness window, explicit source/freshness labels, CSV fallback, duplicate cleanup, and missing-value handling.
- Daily and compounded returns, CAGR, annualized volatility, Sharpe, Sortino, drawdown, historical VaR/CVaR, beta, and correlation.
- Causal moving-average, RSI, MACD, Bollinger, volatility, lagged return, momentum, and volume features.
- Logistic Regression, Random Forest, Gradient Boosting, and majority-class baseline comparison with chronological purges, validation-based selection, final holdout results, and expanding-window walk-forward evaluation.
- Moving-average crossover, RSI mean reversion, momentum, expanding-window ML, and buy-and-hold virtual strategies.
- Next-open execution, open-to-open holding returns, transaction cost and slippage controls, a drawdown stop, trade history, and gross versus net performance.
- Long-only portfolio weighting, minimum-volatility and maximum historical Sharpe optimizers, an efficient frontier, return correlation, diversification ratio, effective holdings, Monte Carlo allocations, and downloadable CSVs.
- Tests, Dockerfile, GitHub Actions CI, reproducible aggregate experiment script, and interview notes.

## Technology

Python 3.11+, Streamlit, Pandas, NumPy, scikit-learn, Plotly, SQLite, yfinance, SciPy, and Pytest. The UI uses Streamlit components and Plotly only; there is no paid API or brokerage integration.

## Architecture

```mermaid
flowchart LR
  UI[Streamlit pages] --> ING[Market data service]
  ING --> YF[yfinance adjusted daily bars]
  ING --> DB[(SQLite local cache)]
  CSV[User OHLCV CSV] --> PRE[Validation and cleaning]
  YF --> PRE
  DB --> PRE
  PRE --> ANA[Return and risk analytics]
  PRE --> FE[Trailing feature engineering]
  FE --> ML[Purged chronological ML]
  PRE --> BT[Virtual next-open backtester]
  ANA --> PORT[Portfolio optimizer]
  ML --> UI
  BT --> UI
  PORT --> UI
  ANA --> UI
```

### Data pipeline

The data service requests `auto_adjust=True`, which asks yfinance to return OHLC values adjusted for splits and distributions as provided by Yahoo Finance. It sorts dates, removes duplicate dates, drops bars with missing prices, removes malformed OHLC values, and stores normalized rows locally. An uploaded CSV can contain `Adj Close`, in which case OHLC is scaled by `Adj Close / Close`; a CSV without that field is assumed to contain already-adjusted prices. End dates entered in the UI are inclusive; yfinance's exclusive end is adjusted internally.

`^NSEI` is the NIFTY 50 price index. It is a useful broad-market reference, but it is not the NIFTY total-return index, so comparisons against dividend-adjusted individual stocks are not perfectly apples-to-apples.

The [yfinance README](https://github.com/ranaroussi/yfinance#legal-stuff) says it is unaffiliated with Yahoo and that Yahoo Finance API use is intended for personal use. Review [Yahoo's terms](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html) before using or sharing downloaded data. QuantScope does not ship raw provider bars. A public hosted instance that serves Yahoo-derived market data needs a source and license that permit public serving; this repository does not include a licensed redistributable feed.

The local cache is under `~/.quantscope/market_cache.sqlite3` unless `QUANTSCOPE_HOME` or `QUANTSCOPE_DB` is set. Cache files and market rows are ignored by Git. Yahoo Finance is an unofficial source, may limit requests, and has terms and redistribution restrictions; users should review applicable terms. QuantScope does not bundle price histories.

### Machine learning methodology

At close *t*, the label is 1 if adjusted close at *t+1* is greater than adjusted close at *t*. Features are trailing indicators and returns available at close *t*. The chronological split is 60% train, 20% validation, and 20% test with one-row gaps so a next-session label does not cross a boundary. The logistic model's scaler is inside its sklearn pipeline and is fit only on training data. Validation F1 chooses the candidate. Each model is then refit on purged development data and evaluated on the final holdout once. The majority baseline predicts the training majority class. Walk-forward validation uses expanding earlier windows and excludes the terminal test block.

Accuracy can be misleading with imbalanced labels. Precision, recall, F1, ROC-AUC, confusion matrices, and feature importance are shown. The output is a probability estimate from historical patterns, not a calibrated guarantee or trading recommendation. No performance level is promised.

### Backtesting methodology

Signals are formed at a session close and executed at the next available open. The simulator applies the new exposure to the following open-to-open return interval. Transaction costs plus slippage are charged on changes in signed exposure. A drawdown stop can disable later entries. The UI reports gross and after-cost equity, P&L, risk metrics, trade history, win rate, and buy-and-hold comparison. This is a virtual simulation and omits taxes, market impact, liquidity constraints, borrow fees, and exact corporate-action cash-flow accounting.

## Financial formulas

For adjusted prices `P_t`, simple return is `r_t = P_t / P_(t-1) - 1`; compounded return is `Π(1 + r_t) - 1`. CAGR is `(Π(1 + r_t))^(252/n) - 1`. Annualized volatility is sample standard deviation times `√252`. Sharpe is mean daily excess return over sample standard deviation times `√252`; Sortino uses the root mean square of negative excess returns. Maximum drawdown is the minimum of wealth divided by its previous running peak minus one. Historical 95% VaR is the negative 5th return quantile; CVaR is the negative mean of returns at or below that quantile. Beta is sample covariance with the benchmark divided by benchmark sample variance. These are historical estimates with stated assumptions, not forecasts.

## Experiment results

The report below is generated by the experiment script from provider data and contains aggregate statistics only. It is not a published or redistributable price dataset. Results can vary as the provider revises history or returns different observations.

Local run on 31 December 2026, requested window 2020-01-01 through 2026-12-30:

- Six stocks completed, zero failures; each returned 1,732 daily bars (10,392 stock-session observations total). The feature builder produced 19 features and 1,680 usable labeled rows per stock after warm-up and target alignment.
- Validation-selected model holdout accuracy ranged from 42.3% (TCS) to 53.0% (SBIN). None of the six selected models exceeded its majority baseline's holdout F1 (selected model F1 0.409–0.622; majority baseline F1 0.606–0.706). This is evidence that these features did not improve holdout F1 in this run.
- The long-only 20/50 moving-average strategy after 10 bps transaction cost plus 5 bps slippage per exposure change ranged from −7.1% (HDFCBANK) to +154.1% (SBIN) over the full sample. It lagged that stock's gross buy-and-hold return for five of six stocks; INFY was the exception by about 2.9 percentage points. This full-period strategy comparison is descriptive and is not an untouched strategy test.
- NIFTY 50 compounded return was 105.9% over the aligned period. Buy-and-hold cost impact ranged from 0.20 to 0.54 percentage points in the same single run.
- One-shot SQLite reads took about 0.006–0.010 seconds versus 0.76–1.35 seconds for initial downloads (measured ratio 118×–217×). This is a machine- and network-specific cache timing, not a general speed guarantee.

Per-symbol model results are in [`reports/model_comparison.csv`](reports/model_comparison.csv); methodology and findings are also summarized in [`reports/EXPERIMENT.md`](reports/EXPERIMENT.md).

See [`reports/experiment_summary.json`](reports/experiment_summary.json), [`reports/experiment_by_stock.csv`](reports/experiment_by_stock.csv), and [`reports/model_comparison.csv`](reports/model_comparison.csv) for the completed local run and per-model measures. To reproduce it:

```bash
python scripts/run_experiment.py --start 2020-01-01 --end 2026-12-30
```

If the data service is unavailable, the script records per-ticker failures or exits without claiming an experiment. The SQLite cache can make repeated requests faster; the report records timings measured on the machine that ran the experiment.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). The first uncached request needs internet access. If market data cannot be reached, import an OHLCV CSV from the sidebar. The app will show a useful error rather than invent prices.

### Docker

```bash
docker build -t quantscope .
docker run --rm -p 8501:8501 -v quantscope-cache:/root/.quantscope quantscope
```

### Streamlit Community Cloud

`runtime.txt` selects Python 3.12 and `requirements.txt` provides the app dependencies. Follow the [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) to connect GitHub and select repository `raghav-lab/QuantScope`, branch `main`, and `app.py`. The current yfinance source is described as personal-use-only, so do not expose provider-returned market data in a public app without appropriate data rights. For a public deployment, first use a provider that permits public display or an authorized redistributable CSV source. The local app remains runnable without deployment.

### Tests and dependency audit

```bash
python -m pytest -q
python -m compileall -q app.py quantscope scripts tests
python -m pip install pip-audit
python -m pip_audit
```

GitHub Actions runs the test suite and compile check on Python 3.11 and 3.12. Provider calls are mocked in unit tests; market availability is verified separately by the experiment run.

The local `pip-audit` run on 31 December 2026 flagged one transitive finding: Pillow 13.0.0, CVE-2026-137940, for an `ImageMath` integer divide/modulo crash path. The package index available for this run did not offer a fixed version. QuantScope accepts CSV uploads only and does not call Pillow `ImageMath`, but the transitive finding remains unresolved and should be rechecked as updated Pillow builds become available. [Pillow security advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9).

## Limitations and next steps

- yfinance is unofficial and data coverage, adjustments, and rate limits can change. It is not a licensed real-time exchange feed.
- The project is daily-bar only. Intraday fills, bid/ask spreads, partial fills, taxes, circuit limits, and order-book liquidity are not simulated.
- Historical model metrics are sensitive to the chosen period and market regime. The probability output is not calibrated, and classification accuracy does not imply profitable trading.
- Optimizer estimates use historical sample means and covariance; estimated returns are particularly noisy.
- The desktop dashboard uses responsive Streamlit columns, but physical mobile devices and browser-specific layouts have not been exhaustively tested.
- Future work: probability calibration on development folds, regime-aware evaluation, more robust execution modeling, and a licensed market data source when an appropriate free source is available.

## Educational-use disclaimer

QuantScope is for learning, interview discussion, and historical research only. It is not investment advice, a recommendation, or an offer to buy or sell a security. Historical performance does not guarantee future results. No broker is connected and no real orders can be placed.
