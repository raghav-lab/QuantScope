# QuantScope historical experiment

Run date: 31 December 2026. Requested date window: 1 January 2020 through 30 December 2026 inclusive.

## Coverage

Six equities completed: RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, ICICIBANK.NS, and SBIN.NS. Each produced 1,732 daily price bars, for 10,392 stock-session observations total. The builder retained 1,680 labeled rows and 19 features per stock after indicator warm-up and dropping the final unknown next-session label. `^NSEI` was used as the broad-market comparison. It is a price index rather than a total-return index, so its return is not perfectly comparable with distribution-adjusted stock prices.

## Model results

Each stock used a 60/20/20 chronological train, validation, and test split with a one-row purge at both boundaries. Validation F1 selected the reported model; the final test period was evaluated once. The majority baseline was fitted to the development class share. The scaler for Logistic Regression is fit inside its pipeline on model training data.

| Ticker | Validation-selected model | Holdout accuracy | Holdout F1 | Majority holdout F1 |
|---|---|---:|---:|---:|
| RELIANCE.NS | Random Forest | 0.479 | 0.501 | 0.656 |
| TCS.NS | Logistic Regression | 0.423 | 0.409 | 0.617 |
| INFY.NS | Gradient Boosting | 0.488 | 0.545 | 0.606 |
| HDFCBANK.NS | Gradient Boosting | 0.461 | 0.557 | 0.631 |
| ICICIBANK.NS | Gradient Boosting | 0.455 | 0.573 | 0.651 |
| SBIN.NS | Gradient Boosting | 0.530 | 0.622 | 0.706 |

In this holdout, none of the validation-selected models exceeded the majority baseline on F1. The selected model's ROC-AUC ranged from 0.438 to 0.534. The result is a useful negative finding: these features and model settings did not demonstrate useful next-session classification skill in this sample.

## Strategy and benchmark observations

The 20/50 moving-average strategy was run over the full history, with close signals executed at next open and 15 basis points charged per unit of exposure change (10 bps cost plus 5 bps slippage). This is a full-sample descriptive backtest, not a holdout strategy evaluation.

| Ticker | Moving average, net total return | Buy and hold, gross total return | MA after-cost max drawdown |
|---|---:|---:|---:|
| RELIANCE.NS | 2.2% | 81.6% | −44.9% |
| TCS.NS | 9.3% | 35.6% | −38.9% |
| INFY.NS | 82.9% | 80.1% | −38.4% |
| HDFCBANK.NS | −7.1% | 43.5% | −45.6% |
| ICICIBANK.NS | 96.6% | 220.4% | −29.7% |
| SBIN.NS | 154.1% | 259.0% | −31.8% |

The strategy lagged buy-and-hold on five of six symbols. NIFTY 50's compounded return was 105.9% for the aligned window. These returns ignore taxes, market impact, liquidity, and other real execution frictions.

## Cache timing

Initial provider calls took 0.76–1.35 seconds, and immediate SQLite reads took 0.006–0.010 seconds. The observed single-run ratio was 118×–217×. These are measurements from one machine, one network, one market-data window, and a warm local cache. They do not establish a general speed guarantee.

## Artifacts and limits

- `experiment_summary.json`: machine-readable aggregate metadata and per-stock results.
- `experiment_by_stock.csv`: one aggregate row per stock.
- `model_comparison.csv`: validation and final holdout metrics for all models and the baseline.

No downloaded market price rows are saved in the repository. yfinance is unofficial and may revise data or limit requests. The aggregate figures are tied to this exact run and may change when the provider history changes.
