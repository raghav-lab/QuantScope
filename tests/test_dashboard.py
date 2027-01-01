from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from quantscope.dashboard.components import (adaptive_date_axis, format_inr, percent,
                                             signed_percent)
from quantscope.dashboard.sessions import load_public_replay, save_public_replay
from quantscope.simulation.replay import ReplayConfig, ReplayEngine


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_rupee_format_uses_indian_grouping_and_visible_negative_sign():
    assert format_inr(5_000_000) == "₹50,00,000.00"
    assert format_inr(-123_456.78) == "−₹1,23,456.78"
    assert percent(-0.0215) == "−2.15%"
    assert signed_percent(0.0425) == "+4.25%"


def test_public_replay_registry_keeps_random_session_state_separate():
    first, second = object(), object()
    save_public_replay("ui-test-session-alpha", first)
    save_public_replay("ui-test-session-beta", second)

    assert load_public_replay("ui-test-session-alpha") is first
    assert load_public_replay("ui-test-session-beta") is second
    assert load_public_replay("ui-test-session-unknown") is None


def test_replay_charts_use_day_labels_for_short_windows_and_months_for_long_ones():
    short = adaptive_date_axis(go.Figure(), pd.date_range("2024-12-31", periods=4, freq="B"))
    long = adaptive_date_axis(go.Figure(), pd.date_range("2024-01-01", periods=365, freq="D"))

    assert short.layout.xaxis.tickformat == "%d %b"
    assert short.layout.xaxis.dtick == 86_400_000
    assert long.layout.xaxis.tickformat == "%b %Y"


def test_dashboard_has_direct_grouped_destinations_and_guided_start():
    app = AppTest.from_file(APP_PATH).run(timeout=30)

    assert not app.exception
    assert app.radio(key="qs_experience_mode").value == "Beginner"
    assert {item.label for item in app.expander} >= {
        "Overview", "AI Research", "Simulations", "Portfolio & Risk", "Resources"
    }
    destinations = {item.value for item in app.page_link}
    assert {
        "Dashboard", "Market Overview", "Stock Explorer", "Machine Learning Lab",
        "AI Explanations", "Model Reliability", "News Sentiment", "Market Time Machine",
        "Human vs AI", "Strategy Backtesting", "Portfolio Optimizer", "Risk Analytics",
        "Stress Simulator", "Research Reports", "Learn Finance", "Methodology",
    } <= destinations
    buttons = {item.label for item in app.button}
    assert {"Start a simulation", "Take a guided tour", "Next", "Skip tour"} <= buttons
    assert any("Your portfolio chart appears after you start a simulation" in item.value for item in app.info)


def test_experience_switch_keeps_replay_state_and_has_no_legacy_navigation_dropdown():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    index = pd.bdate_range("2024-01-02", periods=4)
    closes = np.array([100.0, 101.0, 102.0, 103.0])
    bars = pd.DataFrame({"Open": closes, "High": closes + 1, "Low": closes - 1,
        "Close": closes, "Volume": np.full(len(index), 1000.0),
        "Dividends": np.zeros(len(index)), "Stock Splits": np.zeros(len(index))}, index=index)
    engine = ReplayEngine({"TEST.NS": bars}, ReplayConfig(start_date=index[0].date().isoformat()))
    app.session_state["replay_engine"] = engine

    app.radio(key="qs_experience_mode").set_value("Advanced").run(timeout=30)

    assert not app.exception
    assert app.radio(key="qs_experience_mode").value == "Advanced"
    assert app.session_state["replay_engine"].session_id == engine.session_id
    assert all(getattr(item, "key", None) != "navigation" for item in app.selectbox)
