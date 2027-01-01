# Data sources

## Market prices

The default provider is yfinance, an unofficial interface to Yahoo Finance. The standard analytics path requests adjusted daily bars (`auto_adjust=True`). The replay path requests unadjusted OHLC plus dated dividends and split actions (`auto_adjust=False`, `actions=True`) so the replay ledger applies corporate actions on their effective dates.

Supported defaults are RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, ICICIBANK.NS, SBIN.NS, and `^NSEI`. The benchmark is a NIFTY 50 price index. Provider availability, historical revisions, completeness, and permitted display vary. Read [yfinance's legal note](https://github.com/ranaroussi/yfinance#legal-stuff), Yahoo's [terms of service](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html), and applicable exchange data terms before redistribution. This repository does not publish downloaded price rows and should not be hosted publicly with provider data unless the data rights allow it.

The SQLite cache is local and freshness labeled. A stale local cache can be used after provider failure. Cache presence does not prove that the provider permits publication.

## OHLCV CSV

Adjusted-price CSVs use `Date,Open,High,Low,Close,Volume`; `Adj Close` is accepted and scales OHLC by `Adj Close / Close`. A `Ticker` column may be provided for a single requested symbol. Upload limits are 10 MiB and 50,000 rows.

For Market Time Machine, the raw CSV schema is `Date,Open,High,Low,Close,Volume` with optional `Dividends,Stock Splits`. Those fields must be unadjusted. One ticker is selected in the UI. The importer rejects malformed dates, invalid OHLC relationships, nonfinite numeric values, negative actions, or negative volume.

## News

No news API, provider, licensed historical archive, or current collection job is configured. Historical sentiment experiments therefore remain unavailable until the user supplies a permitted, timestamped CSV. No headlines are included in the repository.

Required columns: `headline,published_at,ticker,source`. Optional columns: `source_url,retrieved_at`. Naive publication times use the explicitly selected source timezone (default Asia/Kolkata); timezone-aware values are converted to Asia/Kolkata. URLs must be absolute HTTP(S). The importer caps files at 10 MiB and 50,000 rows and retains publication/retrieval provenance. Users must supply data they have permission to process and respect source licenses, rate limits, and access controls.

The company linker uses a small explicit alias list. The lexicon fallback is transparent but not trained on financial language. FinBERT (`ProsusAI/finbert`) is an optional open-source model loaded on explicit CPU inference; the project does not redistribute model weights.

## Files and retention

Downloaded market rows, replay snapshots, session events, and trades remain in the user's local SQLite database under `~/.quantscope/` by default. The repository ignores local databases, environment files, cache artifacts, and downloaded data.
