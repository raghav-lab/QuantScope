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

## Production-readiness performance comparison

`scripts/performance_probe.py` runs a repeatable seed-1701 synthetic workload. The baseline was checked out from commit `2ceea4d` and the optimized result from this branch on the same Python 3.13.2 environment and machine. Each revision was measured in three sequential runs; the table reports the median wall-clock milliseconds. Use these as a local comparison, not a capacity estimate.

| Workload | Baseline | Optimized | Change |
|---|---:|---:|---:|
| App process start to health | 562.8 ms | 626.1 ms | +63.3 ms |
| Dashboard first content | 2,514.8 ms | 2,614.3 ms | +99.5 ms |
| Sampled app RSS | 228.0 MB | 217.5 MB | −10.5 MB |
| Train and evaluate 800 rows, 19 features | 883.8 ms | 888.6 ms | +4.8 ms |
| One-row prediction, mean of 100 | 14.0293 ms | 15.9582 ms | +1.9289 ms |
| Replay 4 assets across 50 sessions | 2,139.8 ms | 191.5 ms | 91.1% lower (11.2×) |
| Stress 2,500 paths × 21 sessions | 12.7 ms | 13.1 ms | +0.4 ms |
| SQLite write 800 rows | 15.2 ms | 15.8 ms | +0.6 ms |
| SQLite read 800 rows | 6.4 ms | 7.4 ms | +1.0 ms |

The replay workload was the measured optimization target. It reuses bounded same-session slices and point-in-time adjusted signal data and avoids fitting the ML competitor before its warm-up data exists. All three replay measurements improved substantially, from 2,101.0–2,162.0 ms before to 186.5–200.4 ms after. The remaining metrics varied between runs; no improvements are claimed for them. Process RSS is sampled rather than continuously profiled. Browser startup, hardware, operating-system scheduling, and process timing affect these measurements. They are local engineering benchmarks, not hosted service performance or a capacity claim.

## Upgrade evaluation status

The prior holdout informed development and is not reused as a new independent estimate. No later daily price session was available in the requested time window, and no licensed news archive was supplied. Therefore there are no new claims for reliability-aware strategy returns, abstention gains, sentiment lift, or upgraded model accuracy. Threshold selection, stress math, alignment, and accounting are tested with isolated synthetic fixtures, but those tests are not market performance results.

No new market-performance result is claimed. The measurements above cover synthetic engineering workloads only. Rerun the data experiment on a genuinely new period after it becomes available and before tuning against it if a fresh evaluation is required.
