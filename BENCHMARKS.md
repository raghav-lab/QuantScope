# Benchmarks and measured results

## Retained market experiment

The existing experiment was run on 31 December 2026 over 1 January 2020 through 30 December 2026. It completed six Indian equities, 1,732 bars each (10,392 stock-session price observations total). After indicator warm-up and the final unknown label were removed, each symbol had 1,680 labeled rows and 19 technical features. Model comparison used purged chronological train/validation/test splits. See [`reports/EXPERIMENT.md`](reports/EXPERIMENT.md), [`reports/experiment_by_stock.csv`](reports/experiment_by_stock.csv), and [`reports/model_comparison.csv`](reports/model_comparison.csv).

| Ticker | Validation-selected model | Test accuracy | Test F1 | Majority test F1 |
|---|---|---:|---:|---:|
| RELIANCE.NS | Random Forest | 0.479 | 0.501 | 0.656 |
| TCS.NS | Logistic Regression | 0.423 | 0.409 | 0.617 |
| INFY.NS | Gradient Boosting | 0.488 | 0.545 | 0.606 |
| HDFCBANK.NS | Gradient Boosting | 0.461 | 0.557 | 0.631 |
| ICICIBANK.NS | Gradient Boosting | 0.455 | 0.573 | 0.651 |
| SBIN.NS | Gradient Boosting | 0.530 | 0.622 | 0.706 |

No selected model beat the majority baseline on F1. The selected model's ROC-AUC ranged from 0.438 to 0.534. The six model results are negative evidence for this feature/model setup, not proof about all financial ML.

The full-window 20/50 moving-average descriptive backtest lagged gross buy-and-hold on five of six stocks. NIFTY 50 compounded return was 105.9% over its aligned sample. Because this backtest used the full period, it is not an untouched holdout strategy comparison.

## Cache measurement

The retained single-machine run recorded 0.76–1.35 seconds for initial provider calls and 0.006–0.010 seconds for immediate SQLite reads, a measured 118×–217× ratio. This one warm-cache timing is machine, network, provider, and window specific; it is not a service-level or capacity claim.

## Upgrade evaluation status

The prior holdout informed development and is not reused as a new independent estimate. No later daily price session was available in the requested time window, and no licensed news archive was supplied. Therefore there are no new claims for reliability-aware strategy returns, abstention gains, sentiment lift, or upgraded model accuracy. Threshold selection, stress math, alignment, and accounting are tested with isolated synthetic fixtures, but those tests are not market performance results.

This run did not record peak memory usage or whole-dashboard/model-training runtime. No such figures are claimed. Rerun the data experiment on a genuinely new period after it becomes available and before tuning against it if a fresh evaluation is required.
