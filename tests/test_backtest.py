import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.engine import run_backtest
from quantscope.backtesting.strategies import moving_average_crossover


def _bars(opens):
    index = pd.bdate_range("2024-01-02", periods=len(opens))
    values = np.asarray(opens, dtype=float)
    return pd.DataFrame({"Open": values, "High": values * 1.01, "Low": values * .99,
                         "Close": values, "Volume": 1000}, index=index)


def test_signal_executes_at_next_open():
    bars = _bars([100, 110, 121, 121])
    signal = pd.Series([1, 0, 0, 0], index=bars.index)
    result = run_backtest(bars, signal, initial_capital=1000, transaction_cost_bps=0, slippage_bps=0)
    assert result.equity.position.iloc[0] == 0
    assert result.equity.position.iloc[1] == 1
    assert np.isclose(result.equity.net_return.iloc[1], .1)
    assert result.equity.position.iloc[2] == 0


def test_costs_reduce_results_and_charge_entry_exit():
    bars = _bars([100, 100, 110, 110, 110])
    signal = pd.Series([1, 1, 1, 0, 0], index=bars.index)
    free = run_backtest(bars, signal, transaction_cost_bps=0, slippage_bps=0)
    costly = run_backtest(bars, signal, transaction_cost_bps=10, slippage_bps=5)
    assert costly.metrics["final_equity"] < free.metrics["final_equity"]
    assert costly.metrics["total_cost_fraction"] > 0
    assert costly.equity.cost_fraction.sum() > (10 + 5) / 10000


def test_drawdown_stop_and_input_validation():
    bars = _bars([100, 100, 80, 70, 75, 80])
    signal = pd.Series(1.0, index=bars.index)
    result = run_backtest(bars, signal, max_drawdown_stop=.1)
    assert (result.equity.position == 0).any()
    with pytest.raises(ValueError):
        run_backtest(bars, signal, initial_capital=0)
    with pytest.raises(ValueError):
        moving_average_crossover(bars, short=20, long=10)
