"""Fetch a reproducible aggregate experiment; never writes downloaded price rows."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

# Support the documented `python scripts/run_experiment.py` invocation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from quantscope.analytics.metrics import daily_returns, performance_metrics
from quantscope.backtesting.engine import run_backtest
from quantscope.backtesting.strategies import buy_and_hold, moving_average_crossover
from quantscope.config import DB_PATH, DEFAULT_TICKERS
from quantscope.data.database import MarketCache
from quantscope.data.market_data import get_market_data
from quantscope.ml.pipeline import evaluate_models, make_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default=(date.today() - timedelta(days=1)).isoformat())
    parser.add_argument("--tickers", nargs="*", default=list(DEFAULT_TICKERS.values())[:-1])
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stock_records, model_records, failures = [], [], []
    total_observations, total_feature_rows = 0, 0
    benchmark_returns = None
    try:
        benchmark_bars = get_market_data("^NSEI", args.start, args.end, force_refresh=True).frame
        benchmark_returns = daily_returns(benchmark_bars.Close).rename("NIFTY 50")
    except Exception as exc:
        failures.append({"ticker": "^NSEI", "error": f"{type(exc).__name__}: {exc}"})
        print(f"^NSEI benchmark: FAILED: {type(exc).__name__}: {exc}")
    for ticker in args.tickers:
        try:
            before = time.perf_counter()
            market = get_market_data(ticker, args.start, args.end, force_refresh=True)
            download_seconds = time.perf_counter() - before
            cache = MarketCache(DB_PATH)
            before = time.perf_counter()
            cached = get_market_data(ticker, args.start, args.end, cache=cache)
            cache_seconds = time.perf_counter() - before
            bars = market.frame
            x, y = make_dataset(bars)
            table, report, _ = evaluate_models(x, y, seed=17)
            comparison = table.assign(ticker=ticker)
            model_records.extend(comparison.to_dict(orient="records"))
            fast = run_backtest(bars, moving_average_crossover(bars, 20, 50),
                                initial_capital=100_000, transaction_cost_bps=10, slippage_bps=5)
            hold_gross = run_backtest(bars, buy_and_hold(bars), initial_capital=100_000,
                                      transaction_cost_bps=0, slippage_bps=0)
            hold_cost = run_backtest(bars, buy_and_hold(bars), initial_capital=100_000,
                                     transaction_cost_bps=10, slippage_bps=5)
            nifty_window = None
            if benchmark_returns is not None:
                stock_returns = daily_returns(bars.Close)
                aligned = pd.concat([stock_returns.rename("stock"), benchmark_returns], axis=1).dropna()
                nifty_window = performance_metrics(aligned["NIFTY 50"])
            m = report["test"][report["selected_model_by_validation_f1"]]
            row = {
                "ticker": ticker, "observations": len(bars), "feature_rows": len(x),
                "features": x.shape[1], "first_date": bars.index[0].date().isoformat(),
                "last_date": bars.index[-1].date().isoformat(),
                "selected_by_validation_f1": report["selected_model_by_validation_f1"],
                "holdout_accuracy": m["accuracy"], "holdout_precision": m["precision"],
                "holdout_recall": m["recall"], "holdout_f1": m["f1"], "holdout_roc_auc": m["roc_auc"],
                "ma_crossover_after_cost_total_return": fast.metrics["total_return"],
                "ma_crossover_after_cost_max_drawdown": fast.metrics["max_drawdown"],
                "buy_hold_gross_total_return": hold_gross.metrics["total_return"],
                "buy_hold_after_cost_total_return": hold_cost.metrics["total_return"],
                "buy_hold_cost_impact": hold_gross.metrics["total_return"] - hold_cost.metrics["total_return"],
                "nifty50_aligned_total_return": nifty_window["total_return"] if nifty_window else np.nan,
                "nifty50_aligned_cagr": nifty_window["cagr"] if nifty_window else np.nan,
                "buy_hold_cagr_minus_nifty50_cagr": hold_gross.metrics["cagr"] - nifty_window["cagr"] if nifty_window else np.nan,
                "download_seconds": download_seconds, "sqlite_read_seconds": cache_seconds,
                "cache_speedup": download_seconds / cache_seconds if cache_seconds > 0 else np.nan,
                "cache_source": cached.source,
            }
            stock_records.append(row)
            total_observations += len(bars)
            total_feature_rows += len(x)
            print(f"{ticker}: {len(bars)} rows; validation-selected {row['selected_by_validation_f1']}; holdout accuracy {m['accuracy']:.3f}")
        except Exception as exc:
            failures.append({"ticker": ticker, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{ticker}: FAILED: {type(exc).__name__}: {exc}")
    if stock_records:
        stock_table = pd.DataFrame(stock_records)
        stock_table.to_csv(args.output / "experiment_by_stock.csv", index=False)
        pd.DataFrame(model_records).to_csv(args.output / "model_comparison.csv", index=False)
        output = {
            "experiment": "QuantScope Indian equity historical research",
            "start_requested": args.start, "end_requested_inclusive": args.end,
            "tickers_requested": args.tickers, "stocks_completed": len(stock_records),
            "stocks_failed": failures, "total_price_observations_across_stocks": total_observations,
            "total_feature_observations": total_feature_rows,
            "engineered_features_per_stock": int(stock_records[0]["features"]),
            "rows": stock_records,
            "methodology": "One-session direction labels; purged chronological train/validation/test; validation F1 selects model; holdout evaluated once; backtests use next-open fills, open-to-open returns, 10 bps cost and 5 bps slippage per exposure change.",
            "data_note": "Aggregate metrics only. No downloaded price history is included. Yahoo Finance availability and licensing may vary.",
        }
        def safe_json(value):
            if isinstance(value, dict):
                return {key: safe_json(item) for key, item in value.items()}
            if isinstance(value, list):
                return [safe_json(item) for item in value]
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                return None
            if isinstance(value, np.integer):
                return int(value)
            return value
        (args.output / "experiment_summary.json").write_text(
            json.dumps(safe_json(output), indent=2, allow_nan=False) + "\n")
        print(f"Wrote aggregate results to {args.output}")
    else:
        raise SystemExit("No instrument could be analyzed; no experiment report was written.")


if __name__ == "__main__":
    main()
