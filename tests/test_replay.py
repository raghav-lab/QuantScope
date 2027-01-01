import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.replay import ReplayConfig, ReplayEngine
from quantscope.simulation.store import ReplayStore


def raw_bars(close, *, opens=None, dividends=None, splits=None, dates=None):
    values = np.asarray(close, dtype=float)
    index = pd.DatetimeIndex(pd.bdate_range("2024-01-02", periods=len(values)) if dates is None else dates)
    open_values = values if opens is None else np.asarray(opens, dtype=float)
    return pd.DataFrame({
        "Open": open_values, "High": np.maximum(open_values, values) * 1.01,
        "Low": np.minimum(open_values, values) * .99, "Close": values,
        "Volume": np.full(len(values), 1000.0),
        "Dividends": np.zeros(len(values)) if dividends is None else dividends,
        "Stock Splits": np.zeros(len(values)) if splits is None else splits,
    }, index=index)


def test_replay_clock_hides_future_and_future_mutations_do_not_change_initial_decisions():
    bars = raw_bars([100, 101, 102, 103, 104, 105])
    config = ReplayConfig(start_date=bars.index[2].date().isoformat(), initial_capital=10_000)
    first = ReplayEngine({"TEST.NS": bars}, config, session_id="same-session")
    changed = bars.copy()
    changed.iloc[3:, changed.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 7
    second = ReplayEngine({"TEST.NS": changed}, config, session_id="same-session")
    assert first.bars_as_of("TEST.NS").index.max() == bars.index[2]
    assert first.orders == second.orders
    with pytest.raises(ValueError, match="beyond its current clock"):
        first.bars_as_of("TEST.NS", bars.index[3])


def test_human_order_fills_at_next_open_and_charges_costs():
    bars = raw_bars([100, 104, 108, 110], opens=[100, 105, 109, 111])
    engine = ReplayEngine({"TEST.NS": bars}, ReplayConfig(
        start_date=bars.index[0].date().isoformat(), initial_capital=10_000,
        transaction_cost_bps=10, slippage_bps=20,
    ))
    engine.place_order("TEST.NS", "buy", 10)
    engine.advance("day")
    trade = next(row for row in engine.trades if row["owner"] == "Human")
    assert trade["date"] == bars.index[1].date().isoformat()
    assert np.isclose(trade["fill_price"], 105 * 1.002)
    assert trade["fee"] > 0
    assert trade["slippage_cost"] > 0
    assert np.isclose(trade["total_cost"], trade["fee"] + trade["slippage_cost"])
    assert engine.portfolios["Human"]["cash"] >= 0


def test_rejects_overselling_and_insufficient_cash_without_negative_balances():
    bars = raw_bars([100, 100, 100])
    engine = ReplayEngine({"TEST.NS": bars}, ReplayConfig(
        start_date=bars.index[0].date().isoformat(), initial_capital=500,
    ))
    with pytest.raises(ValueError, match="exceeds available shares"):
        engine.place_order("TEST.NS", "sell", 1)
    engine.place_order("TEST.NS", "buy", 20)
    engine.advance("day")
    human = engine.portfolios["Human"]
    assert human["cash"] == 500
    assert engine.orders[-1]["status"] == "rejected"
    assert engine.orders[-1]["reason"] == "insufficient cash"
    assert human["cash"] >= 0


def test_split_dividend_and_pending_sell_are_accounted_at_effective_dates():
    bars = raw_bars([100, 101, 51, 52], opens=[100, 100, 50, 52],
                    dividends=[0, 0, .5, 0], splits=[0, 0, 2, 0])
    engine = ReplayEngine({"TEST.NS": bars}, ReplayConfig(
        start_date=bars.index[0].date().isoformat(), initial_capital=10_000,
    ))
    engine.place_order("TEST.NS", "buy", 10)
    engine.advance("day")
    engine.advance("day")
    assert engine.portfolios["Human"]["holdings"]["TEST.NS"] == 20
    assert engine.portfolios["Human"]["dividends"] == 5
    assert np.isclose(engine.portfolios["Human"]["average_cost"]["TEST.NS"],
                      100 * (1 + 15 / 10_000) / 2)
    engine.place_order("TEST.NS", "sell", 20)
    engine.advance("day")
    assert "TEST.NS" not in engine.portfolios["Human"]["holdings"]
    assert engine.portfolios["Human"]["cash"] >= 0


def test_signal_price_adjustments_use_only_actions_known_by_replay_date():
    bars = raw_bars([100, 100, 50, 49.5], dividends=[0, 0, 0, .5], splits=[0, 0, 2, 0])
    before_split = ReplayEngine._point_in_time_adjusted(bars.iloc[:2])
    after_split = ReplayEngine._point_in_time_adjusted(bars.iloc[:3])
    after_dividend = ReplayEngine._point_in_time_adjusted(bars)
    assert before_split.Close.tolist() == [100, 100]
    assert np.allclose(after_split.Close.tolist(), [50, 50, 50])
    assert np.allclose(after_dividend.Close.tolist(), [49.5, 49.5, 49.5, 49.5])


def test_missing_ticker_session_keeps_order_until_next_available_open():
    dates = pd.bdate_range("2024-01-02", periods=4)
    a = raw_bars([100, 101, 102, 103], dates=dates)
    b = raw_bars([50, 52, 54], dates=[dates[0], dates[2], dates[3]])
    engine = ReplayEngine({"A.NS": a, "B.NS": b}, ReplayConfig(
        start_date=dates[0].date().isoformat(), initial_capital=10_000,
    ))
    engine.place_order("B.NS", "buy", 10)
    engine.advance("day")
    assert not any(t["owner"] == "Human" and t["ticker"] == "B.NS" for t in engine.trades)
    engine.advance("day")
    trade = next(t for t in engine.trades if t["owner"] == "Human" and t["ticker"] == "B.NS")
    assert trade["date"] == dates[2].date().isoformat()


def test_session_persists_resumes_and_replays_deterministically(tmp_path):
    bars = raw_bars([100, 101, 102, 103, 104, 105, 106])
    store = ReplayStore(tmp_path / "replay.sqlite3")
    engine = ReplayEngine({"TEST.NS": bars}, ReplayConfig(
        start_date=bars.index[0].date().isoformat(), initial_capital=10_000, seed=19,
    ), store=store, session_id="session-test")
    engine.place_order("TEST.NS", "buy", 5)
    engine.advance("week")
    resumed = store.load("session-test")
    assert resumed.state_digest() == engine.state_digest()
    replayed, matches = store.replay_and_verify("session-test")
    assert matches
    assert replayed.state_digest() == engine.state_digest()
    assert len(store.list_sessions()) == 1
    with store._connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM replay_events").fetchone()[0] > 0
        assert connection.execute("SELECT COUNT(*) FROM replay_trades").fetchone()[0] > 0


def test_future_price_mutation_cannot_change_earlier_multistep_replay():
    values = 100 + np.arange(121) * .2 + np.sin(np.arange(121) / 7) * 2
    original = raw_bars(values)
    changed = original.copy()
    changed.iloc[75:, changed.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 1.7
    config = ReplayConfig(start_date=original.index[0].date().isoformat(), initial_capital=50_000)
    first = ReplayEngine({"TEST.NS": original}, config, session_id="future-test")
    second = ReplayEngine({"TEST.NS": changed}, config, session_id="future-test")
    for _ in range(14):
        first.advance("week")
        second.advance("week")
    assert first.current_date == second.current_date
    assert first.state_digest() == second.state_digest()
