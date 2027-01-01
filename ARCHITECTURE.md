# Architecture

QuantScope keeps the financial calculations separate from Streamlit. Replay, monitoring, news alignment, explainability, and stress engines accept ordinary Python and Pandas values and can be tested without a browser or external provider.

```mermaid
flowchart LR
  UI[Streamlit dashboard] --> DATA[Adjusted market provider]
  DATA --> CLEAN[OHLCV validation]
  DATA --> CACHE[(SQLite market cache)]
  CLEAN --> FEATURES[Trailing feature engineering]
  FEATURES --> MODELS[Chronological ML pipeline]
  MODELS --> RELIABILITY[PSI / KS / calibration / abstention]
  MODELS --> EXPLAIN[SHAP or labeled fallback]
  CLEAN --> BACKTEST[Next-open backtester]
  RAW[Unadjusted bars + dated actions] --> REPLAY[Event-driven replay]
  REPLAY --> LEDGER[Virtual cash and holdings]
  LEDGER --> REPLAYDB[(SQLite replay journal)]
  NEWS[Timestamped CSV] --> ALIGN[Asia/Kolkata session alignment]
  ALIGN --> SENTIMENT[Lexicon or optional FinBERT]
  FEATURES --> NEWSLAB[Technical / sentiment / fused study]
  SENTIMENT --> NEWSLAB
  RETURNS[Aligned returns] --> STRESS[Bootstrap and stress engine]
  MODELS --> REPORTS[Fact-only PDF / safe CSV]
  REPLAY --> REPORTS
  STRESS --> REPORTS
  UI --> DATA
  UI --> REPLAY
  UI --> NEWS
  UI --> STRESS
```

## Local and public runtime modes

`app.py` is the local research entrypoint. It may use yfinance, local CSVs, the user's SQLite cache, and the local replay journal. `public_demo.py` sets `QUANTSCOPE_MODE=public_demo` before the dashboard loads. In that mode, the active data router calls the seeded synthetic OHLCV generator, public tickers are visibly fictional, replay stores are disabled, and uploads or replay state remain in Streamlit session memory. It does not request market data from a provider. News pages show an empty state and never invent headlines. The public deployment omits optional SHAP and FinBERT packages; those remain available in local installs.

## Modules

| Module | Responsibility |
|---|---|
| `quantscope.data.market_data` | Adjusted analytical bars and raw replay bars, provider normalization, cache access, CSV entry points |
| `quantscope.data.preprocessing` / `replay_import` | Ticker, date, OHLCV, size, and corporate-action validation |
| `quantscope.analytics` | Technical indicators, return/risk metrics, portfolio calculations |
| `quantscope.ml.pipeline` | Feature construction, purged chronological splits, training, metrics, prediction rows |
| `quantscope.reliability.monitor` | PSI, KS, regimes, uncertainty, calibration, threshold selection, matured outcomes, strategy comparison |
| `quantscope.ml.explainability` | Lazy SHAP and explicitly labeled model-specific fallback explanations |
| `quantscope.simulation` | Independent event-driven market replay and SQLite persistence |
| `quantscope.risk.stress` | Historical windows, seeded path sampling, stress adjustments, tail risk |
| `quantscope.news` | Provenance-aware CSV ingestion, sentiment, session alignment, A/B/C experiments |
| `quantscope.reports.generator` | Deterministic fact summaries, PDF and formula-safe CSV |
| `quantscope.dashboard` / `app.py` | Streamlit composition, navigation, user controls, charts, and empty states |

## Replay event flow

1. `ReplayConfig` fixes the start date, capital, costs, slippage, seed, and strategy parameters.
2. `ReplayEngine` freezes the supplied raw local market snapshot and sets the clock to the first available session on or after the chosen date.
3. A close signal uses only bars through that close. ML labels end at the current close; preprocessing is fitted only on those prior labeled rows.
4. Human orders and strategy orders are queued for the next available ticker session open. A missing ticker session keeps that order pending.
5. At the open, the engine applies dated cash dividends and split ratios, adjusts any pending order for a split, and checks cash and holdings before the fill.
6. The engine marks each portfolio at the available close, records an event, and writes the snapshot, trades, and event journal in one SQLite transaction.
7. Reproduction replays the stored commands against the frozen snapshot and compares a stable state digest.

Replay signals use a point-in-time adjusted signal series derived only from actions in the bounded replay history; the ledger itself uses raw prices plus explicit effective-date cash/share actions. This avoids retrospectively applying future corporate actions to earlier decisions.

## SQLite tables

```mermaid
erDiagram
  schema_migrations ||--o{ replay_sessions : versions
  replay_sessions ||--o{ replay_events : records
  replay_sessions ||--o{ replay_trades : records
  replay_sessions {
    text session_id PK
    text config_json
    text market_json
    text snapshot_json
    text created_at
    text updated_at
  }
  replay_events {
    text session_id PK
    integer sequence PK
    text event_date
    text kind
    text payload_json
  }
  replay_trades {
    text session_id PK
    integer sequence PK
    text owner
    text ticker
    text trade_date
    text side
    text payload_json
  }
```

The existing market cache stores normalized adjusted analytical bars and separate unadjusted replay bars. Replay stores a bounded local market snapshot per session so resume and deterministic verification do not silently switch to revised provider history. Files are local; SQLite contains no authentication secrets.

## Runtime and optional dependencies

The regular install includes Streamlit, Pandas/NumPy, SciPy, scikit-learn, yfinance, ReportLab, and Pytest. SHAP and Transformers/PyTorch are optional and imported only after the user requests them. The app does not load FinBERT and tree explainers at startup. Local caching holds model objects in the current Streamlit session rather than pickling them to disk.
