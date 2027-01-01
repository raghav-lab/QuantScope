import numpy as np

from quantscope.data import demo, market_data


def test_seeded_demo_data_is_stable_bounded_and_explicitly_synthetic(monkeypatch):
    symbols = {"Demo Equity A": "DEMO_EQ_A", "Synthetic Market Index": "DEMO_INDEX"}
    monkeypatch.setattr(demo, "DEFAULT_TICKERS", symbols)
    monkeypatch.setattr(demo, "BENCHMARK_TICKER", "DEMO_INDEX")
    first = demo.synthetic_market_data("DEMO_EQ_A", "2024-01-01", "2024-04-30")
    second = demo.synthetic_market_data("DEMO_EQ_A", "2024-01-01", "2024-04-30")
    assert first.source == demo.DEMO_SOURCE
    assert first.frame.equals(second.frame)
    assert first.frame.index.min() >= np.datetime64("2024-01-01")
    assert first.frame.index.max() <= np.datetime64("2024-04-30")
    assert (first.frame.High >= first.frame[["Open", "Close"]].max(axis=1)).all()
    assert (first.frame.Low <= first.frame[["Open", "Close"]].min(axis=1)).all()
    assert (first.frame.Volume > 0).all()


def test_public_data_router_uses_generated_bars_without_provider_calls(monkeypatch):
    symbols = {"Demo Equity A": "DEMO_EQ_A", "Synthetic Market Index": "DEMO_INDEX"}
    monkeypatch.setattr(demo, "DEFAULT_TICKERS", symbols)
    monkeypatch.setattr(demo, "BENCHMARK_TICKER", "DEMO_INDEX")
    monkeypatch.setattr(market_data, "PUBLIC_DEMO", True)

    def forbidden(*args, **kwargs):
        raise AssertionError("public demo must not call a market provider")

    monkeypatch.setattr(market_data, "get_market_data", forbidden)
    monkeypatch.setattr(market_data, "get_replay_market_data", forbidden)
    adjusted = market_data.get_active_market_data("DEMO_EQ_A", "2024-01-01", "2024-02-01")
    replay = market_data.get_active_replay_market_data("DEMO_EQ_A", "2024-01-01", "2024-02-01")
    assert adjusted.source == replay.source == demo.DEMO_SOURCE
    assert replay.frame[["Dividends", "Stock Splits"]].eq(0).all(axis=None)


def test_replay_engines_without_store_remain_separate_in_memory_sessions(monkeypatch):
    from quantscope.simulation.replay import ReplayConfig, ReplayEngine

    monkeypatch.setattr(demo, "DEFAULT_TICKERS", {"Demo Equity A": "DEMO_EQ_A"})
    first = demo.synthetic_replay_data("DEMO_EQ_A", "2024-01-01", "2024-02-01")
    second = first.frame.copy()
    a = ReplayEngine({"DEMO_EQ_A": first.frame}, ReplayConfig(start_date="2024-01-02"), store=None)
    b = ReplayEngine({"DEMO_EQ_A": second}, ReplayConfig(start_date="2024-01-02"), store=None)
    assert a.session_id != b.session_id
    assert a.store is b.store is None
