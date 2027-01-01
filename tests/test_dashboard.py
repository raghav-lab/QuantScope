from pathlib import Path

from streamlit.testing.v1 import AppTest

from quantscope import config


def test_dashboard_exposes_grouped_navigation_and_flagship_empty_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "dashboard.sqlite3")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    assert not app.exception
    workspace = app.selectbox(key="navigation")
    assert workspace.value == "SIMULATION · Market Time Machine"
    assert "RESEARCH · Model Reliability" in workspace.options
    assert "PORTFOLIO · Portfolio Optimizer" in workspace.options
    assert any(button.label == "Create deterministic replay" for button in app.button)


def test_dashboard_navigation_reaches_comparison_and_news_empty_states(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "dashboard.sqlite3")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    app.selectbox(key="navigation").set_value("SIMULATION · Human vs AI").run(timeout=30)
    assert not app.exception
    assert any("Start a Market Time Machine session" in item.value for item in app.info)
    app.selectbox(key="navigation").set_value("RESEARCH · Financial News Intelligence").run(timeout=30)
    assert not app.exception
    assert any("No news source is configured" in item.value for item in app.warning)
    assert any("headline,published_at,ticker,source" in item.value for item in app.code)
