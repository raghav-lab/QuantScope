"""Virtual backtest with next-open execution, turnover costs, and a drawdown stop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.analytics.metrics import performance_metrics


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float | int]
    gross_metrics: dict[str, float | int]


def run_backtest(
    bars: pd.DataFrame, signal: pd.Series, *, initial_capital: float = 100_000,
    transaction_cost_bps: float = 10, slippage_bps: float = 5,
    max_drawdown_stop: float | None = None,
) -> BacktestResult:
    """Execute a close-t signal at next open, then hold to the following open.

    P&L intervals are open-to-open. Costs apply to changes in signed exposure
    at each execution. A drawdown stop disables subsequent entries after the
    realized equity curve reaches its configured peak-to-trough threshold.
    """
    if initial_capital <= 0 or transaction_cost_bps < 0 or slippage_bps < 0:
        raise ValueError("Capital must be positive and costs/slippage nonnegative.")
    if max_drawdown_stop is not None and not 0 < max_drawdown_stop < 1:
        raise ValueError("max_drawdown_stop must be between 0 and 1, or None.")
    aligned = bars.join(signal.rename("raw_signal"), how="inner").sort_index()
    if len(aligned) < 4:
        raise ValueError("At least four aligned sessions are needed for next-open backtesting.")
    raw = aligned["raw_signal"].astype(float).clip(-1, 1).fillna(0)
    # Signal formed at close t-1 is executed at Open t.
    position = raw.shift(1).fillna(0)
    open_to_next_open = aligned["Open"].shift(-1) / aligned["Open"] - 1
    # Keep the last open in the ledger so a close signal can pay its exit cost.
    # There is no subsequent return interval there, so its gross return is zero.
    valid = aligned["Open"].notna()
    position = position[valid]
    gross_return = open_to_next_open[valid].fillna(0.0)
    prices = aligned["Open"][valid]
    total_cost_bps = transaction_cost_bps + slippage_bps
    equity_value = float(initial_capital)
    peak = equity_value
    halted = False
    prior_position = 0.0
    net_values, gross_values, costs, executed_positions = [], [], [], []
    for date, target in position.items():
        if halted:
            target = 0.0
        turnover = abs(float(target) - prior_position)
        cost = turnover * total_cost_bps / 10_000
        g = float(gross_return.loc[date]) * float(target)
        net = (1 + g) * (1 - cost) - 1
        equity_value *= 1 + net
        peak = max(peak, equity_value)
        dd = equity_value / peak - 1
        if max_drawdown_stop is not None and dd <= -max_drawdown_stop:
            halted = True
        net_values.append(net)
        gross_values.append(g)
        costs.append(cost)
        executed_positions.append(float(target))
        prior_position = float(target)
    result_index = position.index
    equity = pd.DataFrame(index=result_index)
    equity.index.name = "Date"
    equity["position"] = executed_positions
    equity["asset_open_to_open_return"] = gross_return.to_numpy()
    equity["gross_return"] = gross_values
    equity["cost_fraction"] = costs
    equity["net_return"] = net_values
    equity["gross_equity"] = initial_capital * (1 + equity["gross_return"]).cumprod()
    equity["equity"] = initial_capital * (1 + equity["net_return"]).cumprod()
    equity["drawdown"] = equity["equity"] / equity["equity"].cummax() - 1

    trades = _trade_log(equity, prices, initial_capital)
    metrics = {**performance_metrics(equity["net_return"]),
               "final_equity": float(equity["equity"].iloc[-1]),
               "profit_loss": float(equity["equity"].iloc[-1] - initial_capital),
               "win_rate": float((trades["net_return"] > 0).mean()) if not trades.empty else float("nan"),
               "trade_count": int(len(trades)),
               "total_cost_fraction": float(equity["cost_fraction"].sum())}
    gross_metrics = {**performance_metrics(equity["gross_return"]),
                     "final_equity": float(equity["gross_equity"].iloc[-1]),
                     "profit_loss": float(equity["gross_equity"].iloc[-1] - initial_capital)}
    return BacktestResult(equity, trades, metrics, gross_metrics)


def _trade_log(equity: pd.DataFrame, prices: pd.Series, initial_capital: float) -> pd.DataFrame:
    """Aggregate each contiguous nonzero exposure interval into a trade row."""
    records: list[dict[str, object]] = []
    active: dict[str, object] | None = None
    capital = float(initial_capital)
    for date, row in equity.iterrows():
        current = float(row["position"])
        previous = 0.0 if date == equity.index[0] else float(equity.loc[equity.index[equity.index.get_loc(date)-1], "position"])
        if active is not None and (current != active["side"] or current == 0):
            start = active["entry_date"]
            period = equity.loc[start:date].iloc[:-1] if date != start else equity.loc[start:date]
            holding_return = float((1 + period["net_return"]).prod() - 1) if not period.empty else 0.0
            exit_cost = float(row["cost_fraction"])
            ret = (1 + holding_return) * (1 - exit_cost) - 1
            records.append({"entry_date": start, "exit_date": date, "side": "Long" if active["side"] > 0 else "Short",
                            "entry_price": active["entry_price"], "exit_price": float(prices.loc[date]),
                            "net_return": ret, "pnl": capital * ret})
            capital *= 1 + ret
            active = None
        if current != 0 and active is None:
            active = {"entry_date": date, "side": current, "entry_price": float(prices.loc[date]),
                      "entry_cost": float(row["cost_fraction"])}
    if active is not None:
        start = active["entry_date"]
        period = equity.loc[start:]
        ret = float((1 + period["net_return"]).prod() - 1)
        records.append({"entry_date": start, "exit_date": equity.index[-1],
                        "side": "Long" if active["side"] > 0 else "Short",
                        "entry_price": active["entry_price"], "exit_price": float(prices.iloc[-1]),
                        "net_return": ret, "pnl": capital * ret})
    return pd.DataFrame(records, columns=["entry_date", "exit_date", "side", "entry_price", "exit_price", "net_return", "pnl"])
