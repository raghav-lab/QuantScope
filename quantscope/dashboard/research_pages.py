"""Functional research pages for replay, reliability, explanations, risk, and NLP."""

from __future__ import annotations

import hashlib
from importlib.util import find_spec
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score

from quantscope.analytics.indicators import technical_features
from quantscope.config import (BENCHMARK_TICKER, DB_PATH, DEFAULT_TICKERS,
                               EQUITY_TICKERS, PUBLIC_DEMO)
from quantscope.dashboard.components import COLORS, money, number, percent, style_plot, title
from quantscope.data.market_data import get_active_market_data, get_active_replay_market_data
from quantscope.data.replay_import import import_raw_replay_csv
from quantscope.ml.explainability import (explain_local, global_importance,
    plain_english_explanation, waterfall_components)
from quantscope.ml.pipeline import evaluate_models, make_dataset
from quantscope.news.sentiment import (FinBertSentiment, align_news_to_sessions,
                                       analyze_headlines, event_impact, import_news_csv,
                                       sentiment_features_for_ticker)
from quantscope.news.experiments import evaluate_news_feature_sets
from quantscope.reliability.monitor import (calibration_table, classify_market_regime,
    compare_reliability_strategies, feature_drift, fit_regime_thresholds, model_disagreement,
    prediction_uncertainty, reliability_state, rolling_drift_scores, rolling_prediction_metrics,
    select_abstention_threshold, select_drift_threshold, selective_metrics)
from quantscope.reports.generator import build_research_report, dataframe_csv, report_csv, report_pdf
from quantscope.risk.stress import HISTORICAL_SCENARIOS, historical_scenario, sensitivity_table, simulate_stress
from quantscope.simulation.replay import ReplayConfig, ReplayEngine
from quantscope.simulation.store import ReplayStore


@st.cache_data(ttl=900, show_spinner=False)
def _cached_adjusted(ticker: str, start: date, end: date) -> pd.DataFrame:
    return get_active_market_data(ticker, start, end).frame


@st.cache_data(ttl=900, show_spinner=False)
def _cached_raw(ticker: str, start: date, end: date) -> pd.DataFrame:
    return get_active_replay_market_data(ticker, start, end).frame


def _evaluate(bars: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object], dict[str, object]]:
    features, target = make_dataset(bars)
    return evaluate_models(features, target)


def _model_inputs(bars: pd.DataFrame):
    digest = hashlib.sha256(pd.util.hash_pandas_object(bars, index=True).values.tobytes()).hexdigest()
    cache = st.session_state.setdefault("chronological_model_cache", {})
    if digest in cache:
        return cache[digest]
    features, target = make_dataset(bars)
    table, report, fitted = _evaluate(bars)
    x_train, y_train = fitted["split"].train
    x_val, y_val = fitted["split"].validation
    x_test, y_test = fitted["split"].test
    value = (features, target, table, report, fitted, (x_train, y_train, x_val, y_val, x_test, y_test))
    cache.clear()
    cache[digest] = value
    return value


def _draw_replay(engine: ReplayEngine) -> None:
    summary = engine.summary()
    human = summary.loc[summary.Competitor.eq("Human")].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Replay date", engine.current_date.strftime("%d %b %Y"))
    b.metric("Human portfolio", money(float(human["Portfolio value"])), percent(float(human["Total return"])))
    c.metric("Realized P&L", money(float(human["Realized P&L"])))
    d.metric("Unrealized P&L", money(float(human["Unrealized P&L"])))
    curves = engine.equity_frame()
    if not curves.empty:
        chart = px.line(curves, x="date", y="equity", color="Competitor", labels={
            "date": "Session", "equity": "Portfolio value (₹)"})
        chart.update_layout(yaxis_tickprefix="₹", yaxis_tickformat=",.0f")
        st.plotly_chart(style_plot(chart, 380), width="stretch", key="replay_equity")
    st.subheader("Performance leaderboard")
    st.dataframe(summary.style.format({"Portfolio value": "₹{:,.0f}", "Cash": "₹{:,.0f}",
        "Realized P&L": "₹{:,.0f}", "Unrealized P&L": "₹{:,.0f}", "Total return": "{:.2%}",
        "Annualized volatility": "{:.2%}", "Max drawdown": "{:.2%}", "Sharpe": "{:.2f}",
        "Win rate": "{:.2%}", "Transaction costs": "₹{:,.0f}", "Dividends": "₹{:,.0f}"}),
        hide_index=True, width="stretch")
    holdings = engine.portfolios["Human"]["holdings"]
    holdings_rows = [{"Ticker": ticker, "Shares": quantity,
        "Average cost": engine.portfolios["Human"]["average_cost"].get(ticker, np.nan)}
        for ticker, quantity in holdings.items()]
    left, right = st.columns(2)
    left.subheader("Human holdings")
    left.dataframe(pd.DataFrame(holdings_rows, columns=["Ticker", "Shares", "Average cost"]),
        hide_index=True, width="stretch")
    right.subheader("Recent trades")
    right.dataframe(pd.DataFrame(engine.trades[-20:]), hide_index=True, width="stretch", height=280)
    st.download_button("Download replay leaderboard CSV", summary.to_csv(index=False).encode(),
        "quantscope_replay_leaderboard.csv", "text/csv", key="replay_summary_download")
    st.download_button("Download replay trades CSV", pd.DataFrame(engine.trades).to_csv(index=False).encode(),
        "quantscope_replay_trades.csv", "text/csv", key="replay_trades_download")


@st.fragment(run_every=1)
def _autoplay_fragment() -> None:
    engine = st.session_state.get("replay_engine")
    if engine is None or not st.session_state.get("replay_playing", False):
        return
    now = pd.Timestamp.now().timestamp()
    next_tick = st.session_state.get("replay_next_tick", 0.0)
    if now >= next_tick:
        try:
            engine.advance(st.session_state.get("replay_period", "day"))
        except Exception as exc:
            st.error(f"Replay paused: {exc}")
            st.session_state["replay_playing"] = False
        interval = float(st.session_state.get("replay_interval", 2))
        st.session_state["replay_next_tick"] = now + interval
    st.caption(f"Playback clock: {engine.current_date.date()} · refresh interval {st.session_state.get('replay_interval', 2):g}s")
    _draw_replay(engine)


def render_time_machine(start: date, end: date) -> None:
    title("SIMULATION / FLAGSHIP", "Market Time Machine",
          ("Replay reproducible synthetic sessions, place virtual orders, and compare point-in-time strategies."
           if PUBLIC_DEMO else "Replay unadjusted historical sessions, place virtual orders, and compare with point-in-time strategies."))
    store = None if PUBLIC_DEMO else ReplayStore(DB_PATH)
    with st.expander("Create or resume a replay", expanded=st.session_state.get("replay_engine") is None):
        saved = store.list_sessions() if store is not None else pd.DataFrame()
        saved_ids = saved.session_id.tolist() if not saved.empty else []
        if saved_ids:
            selected = st.selectbox("Saved replay session", saved_ids,
                format_func=lambda value: f"{value[:8]} · {saved.loc[saved.session_id.eq(value), 'current_date'].iloc[0]}")
            if st.button("Resume saved session", width="stretch"):
                st.session_state["replay_engine"] = store.load(selected)
                st.session_state["replay_playing"] = False
        with st.form("create_replay"):
            choices = list(EQUITY_TICKERS)
            tickers = st.multiselect("Synthetic equities" if PUBLIC_DEMO else "Indian equities",
                                     choices, default=choices[:3], key="replay_tickers")
            include_nifty = st.checkbox("Include synthetic market index" if PUBLIC_DEMO
                                        else "Include NIFTY 50 benchmark", value=True)
            start_floor = max(date(2020 if PUBLIC_DEMO else 2000, 1, 1), start)
            latest = max(start_floor + timedelta(days=1), end)
            first_date = st.date_input("Simulation start", value=max(start_floor, latest - timedelta(days=365 * 2)),
                                       min_value=start_floor, max_value=latest - timedelta(days=1))
            capital, costs, slippage = st.columns(3)
            initial = capital.number_input("Virtual capital (₹)", 10_000, 100_000_000, 500_000, step=10_000)
            fee = costs.number_input("Transaction costs (bps / side)", 0.0, 500.0, 10.0)
            slip = slippage.number_input("Slippage (bps / side)", 0.0, 500.0, 5.0)
            raw_file = st.file_uploader("Optional raw OHLCV CSV for the first selected ticker", type="csv",
                help="Date, Open, High, Low, Close, Volume; optional Dividends and Stock Splits. These are unadjusted values.")
            create = st.form_submit_button("Create deterministic replay", type="primary", width="stretch")
        if create:
            if not tickers:
                st.error("Select at least one stock.")
            else:
                selected_tickers = [*tickers, *([BENCHMARK_TICKER] if include_nifty else [])]
                snapshots = {}
                failures = []
                with st.spinner("Loading raw bars and dated corporate actions…"):
                    for ticker in selected_tickers:
                        if raw_file is not None and ticker == tickers[0]:
                            continue
                        try:
                            snapshots[ticker] = _cached_raw(ticker, first_date, latest)
                        except Exception as exc:
                            failures.append(f"{ticker}: {exc}")
                if raw_file is not None:
                    try:
                        snapshots[tickers[0]] = import_raw_replay_csv(raw_file.getvalue(), tickers[0])
                    except Exception as exc:
                        failures.append(f"CSV: {exc}")
                if failures:
                    st.warning("Unavailable inputs: " + "; ".join(failures))
                snapshots = {name: frame for name, frame in snapshots.items() if not frame.empty}
                if snapshots:
                    try:
                        config = ReplayConfig(start_date=first_date.isoformat(), initial_capital=float(initial),
                            transaction_cost_bps=float(fee), slippage_bps=float(slip))
                        engine = ReplayEngine(snapshots, config, store=store)
                        st.session_state["replay_engine"] = engine
                        st.session_state["replay_playing"] = False
                        st.success(f"Replay started on {engine.current_date.date()} with {len(snapshots)} instruments.")
                    except Exception as exc:
                        st.error(f"Could not create replay: {exc}")
                else:
                    st.error("No usable raw market history was found.")

    engine = st.session_state.get("replay_engine")
    if engine is None:
        st.info("Choose synthetic demo bars and a start date above to begin. Replay state stays in this browser session." if PUBLIC_DEMO
                else "Choose raw market data and a starting date above to begin. The replay is persisted in local SQLite.")
        return
    st.caption(f"Session `{engine.session_id[:8]}` · " +
               ("synthetic daily bars · browser-session memory only · seed " if PUBLIC_DEMO
                else "raw prices plus explicit ex-date corporate actions · seed ") + str(engine.config.seed))
    row = st.columns([1, 1, 1, 1.5, 1.2, 1.2])
    period = row[0].selectbox("Step", ["day", "week", "month"], key="replay_period")
    if row[1].button("Advance", type="primary", width="stretch"):
        engine.advance(period)
    if row[2].button("Play" if not st.session_state.get("replay_playing") else "Pause", width="stretch"):
        st.session_state["replay_playing"] = not st.session_state.get("replay_playing", False)
        st.session_state["replay_next_tick"] = 0.0
    row[3].selectbox("Playback interval", [1, 2, 4], index=1, format_func=lambda value: f"{value} sec / step",
                     key="replay_interval")
    if row[4].button("Reset replay"):
        replayed = ReplayEngine(engine.market, engine.config, store=store)
        st.session_state["replay_engine"] = replayed
        st.session_state["replay_playing"] = False
        engine = replayed
    st.caption("Orders entered at today's close queue for the next available session open. Unavailable ticker sessions remain queued until that ticker next trades.")
    orders = st.columns([1.5, 1, 1, 1])
    ticker = orders[0].selectbox("Order ticker", [name for name in engine.available_tickers if name != BENCHMARK_TICKER])
    side = orders[1].selectbox("Side", ["BUY", "SELL"])
    quantity = orders[2].number_input("Shares", min_value=0.01, value=1.0, step=1.0)
    if orders[3].button("Queue order", type="primary"):
        try:
            engine.place_order(ticker, side, quantity)
            st.success(f"{side} {quantity:g} {ticker} queued for next open.")
        except Exception as exc:
            st.error(f"Order rejected: {exc}")
    if st.session_state.get("replay_playing"):
        _autoplay_fragment()
    else:
        _draw_replay(engine)
    with st.expander("Replay integrity and performance notes"):
        if PUBLIC_DEMO:
            st.markdown("- Prices are seeded synthetic weekdays; no exchange holiday calendar or corporate actions are included.\n- Replay state, orders, and uploaded CSV content are held in this Streamlit browser session and are not saved to a shared database.\n- Orders fill at the next synthetic open, with configurable virtual costs and slippage. These demo paths are not market evidence.")
            return
        st.markdown("""
- Each strategy signal uses only bars through the replay close; order execution uses the next available raw open.
- Model training and scaling are repeated from labels whose outcomes are known by the current close.
- Price indicators adjust only for split/dividend actions already observed in the replay; the ledger handles cash dividends and share splits on effective dates.
- Fees and slippage apply to every fill. Share sizing is whole-share for automated competitors; human orders may use fractional shares.
- Competitors are independent, long-only portfolios with the same initial capital. NIFTY remains cash if its history is missing.
- Replay returns omit taxes, market impact, borrow, and intraday execution. This is a research simulator, not a broker.
""")


def render_human_vs_ai() -> None:
    title("SIMULATION / COMPARISON", "Human vs AI", "Inspect the current Market Time Machine scoreboard and every virtual fill.")
    engine = st.session_state.get("replay_engine")
    if engine is None:
        st.info("Start a Market Time Machine session to see the human-versus-strategy comparison.")
        return
    _draw_replay(engine)
    st.subheader("Performance difference from the human portfolio")
    scores = engine.summary().set_index("Competitor")
    base = float(scores.loc["Human", "Total return"])
    leader = scores["Total return"].idxmax()
    gap = float(scores.loc[leader, "Total return"]) - base
    st.info(f"At {engine.current_date.date()}, {leader} leads this replay by {gap:+.2%} in total return versus the human ledger. This compares the same virtual capital and replay dates and describes this run only.")
    comparison = scores[["Total return", "Max drawdown", "Sharpe", "Transaction costs"]].copy()
    comparison["Return gap vs human"] = comparison["Total return"] - base
    st.dataframe(comparison.style.format({"Total return": "{:.2%}", "Max drawdown": "{:.2%}",
        "Sharpe": "{:.2f}", "Transaction costs": "₹{:,.0f}", "Return gap vs human": "{:+.2%}"}),
        width="stretch")
    st.caption("Relative results depend on the chosen universe, starting date, capital, and transaction assumptions. No strategy is assumed to be superior.")


def render_reliability(market) -> None:
    title("RESEARCH / MODEL HEALTH", "Model Reliability", "Monitor distribution shift and only score outcomes after their next-session close is observed.")
    if market is None or market.frame.empty or len(market.frame) < 400:
        st.info("Load at least 400 sessions to build chronological training, validation, and test diagnostics.")
        return
    try:
        features, target, table, report, fitted, split = _model_inputs(market.frame)
        x_train, y_train, x_val, y_val, x_test, y_test = split
        chosen = report["selected_model_by_validation_f1"]
        val = report["validation_predictions"][chosen]
        test = report["test_predictions"][chosen]
        val_p = pd.Series(val["probability"], index=x_val.index)
        val_y = pd.Series(val["actual"], index=x_val.index)
        test_p = pd.Series(test["probability"], index=x_test.index)
        test_y = pd.Series(test["actual"], index=x_test.index)
        abstain = select_abstention_threshold(val_p, val_y)
        reference_end = len(x_train)
        dev_reference = features.iloc[:reference_end]
        val_drift = rolling_drift_scores(dev_reference, x_val, window=min(20, len(x_val)))
        val_error = pd.Series((val_p >= .5).astype(int).to_numpy() != val_y.to_numpy(), index=val_p.index).astype(int)
        try:
            drift_fit = select_drift_threshold(val_drift, val_error)
        except ValueError:
            drift_fit = {"psi_threshold": float("inf"), "validation_error_detection_f1": np.nan,
                         "validation_error_detection_precision": np.nan}
        test_drift = rolling_drift_scores(dev_reference, x_test, window=min(20, len(x_test)))
        current_features = technical_features(market.frame).reindex(columns=features.columns)
        latest_drift = feature_drift(dev_reference, current_features.tail(20), psi_threshold=drift_fit["psi_threshold"])
        close = market.frame.Close
        trailing_vol = close.pct_change().rolling(20).std(ddof=1) * np.sqrt(252)
        thresholds = fit_regime_thresholds(trailing_vol.iloc[:reference_end].dropna())
        regimes = classify_market_regime(close, thresholds)
        current_row = current_features.iloc[[-1]]
        latest_probability = float(fitted["models"][chosen].predict_proba(current_row)[0,
            list(fitted["models"][chosen].classes_).index(1)])
        latest_missing = float(current_row.isna().mean(axis=1).iloc[0])
        state = reliability_state(training_rows=len(x_train), min_training_rows=252,
            probability=latest_probability, threshold=abstain["confidence_threshold"],
            drifted_features=int(latest_drift.psi_drift.sum()), missing_fraction=latest_missing)
        cards = st.columns(6)
        cards[0].metric("Selected by validation F1", chosen)
        cards[1].metric("Prediction", "UP" if latest_probability >= .5 else "DOWN", percent(latest_probability))
        cards[2].metric("Reliability state", state)
        cards[3].metric("Normalized uncertainty", number(prediction_uncertainty(latest_probability)))
        cards[4].metric("Validation coverage", percent(abstain["validation_coverage"]))
        cards[5].metric("Current market regime", str(regimes.iloc[-1]))
        st.caption("The current probability is produced by the validation-selected model fitted through the development period. Holdout scores below remain separate. Feature drift is not evidence by itself that the relationship between features and outcomes changed.")
        left, right = st.columns(2)
        with left:
            st.subheader("Feature distribution drift")
            st.dataframe(latest_drift.style.format({"psi": "{:.4f}", "ks_statistic": "{:.3f}",
                "ks_p_value": "{:.4g}", "current_missing_fraction": "{:.1%}"}),
                hide_index=True, width="stretch", height=330)
            drift_plot = latest_drift.dropna(subset=["psi"]).sort_values("psi", ascending=True).tail(12)
            if not drift_plot.empty:
                st.plotly_chart(style_plot(px.bar(drift_plot, x="psi", y="feature", orientation="h",
                    color_discrete_sequence=[COLORS["amber"]]), 310), width="stretch", key="reliability_psi")
        with right:
            st.subheader("Test-set probability calibration")
            cal = calibration_table(test_p, test_y)
            if not cal.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Ideal", line=dict(dash="dash", color=COLORS["muted"])))
                fig.add_trace(go.Scatter(x=cal.mean_probability, y=cal.observed_rate, mode="lines+markers", name="Observed"))
                fig.update_xaxes(title="Mean predicted probability", range=[0, 1])
                fig.update_yaxes(title="Observed up rate", range=[0, 1])
                st.plotly_chart(style_plot(fig, 320), width="stretch", key="reliability_calibration")
        st.subheader("Matured rolling test outcomes")
        outcome_positions = market.frame.index.get_indexer(x_test.index) + 1
        outcome_dates = [market.frame.index[position] if position < len(market.frame.index) else pd.NaT
                         for position in outcome_positions]
        outcomes = pd.DataFrame({"prediction_date": x_test.index,
            "outcome_date": outcome_dates,
            "probability": test_p.to_numpy(), "actual": test_y.to_numpy()}).dropna()
        rolling = rolling_prediction_metrics(outcomes, as_of=market.frame.index[-1], window=60)
        if rolling.empty:
            st.info("No test prediction outcome has matured in the selected price history.")
        else:
            fig = px.line(rolling, x="outcome_date", y=["accuracy", "f1", "brier_score"],
                          labels={"value": "Score", "variable": "Metric"})
            st.plotly_chart(style_plot(fig, 320), width="stretch", key="reliability_rolling")
        st.subheader("Test performance by market regime")
        by_regime = pd.DataFrame({"actual": test_y, "probability": test_p,
            "regime": regimes.reindex(x_test.index)}).dropna()
        regime_rows = []
        for regime, subset in by_regime.groupby("regime", sort=False):
            predicted = (subset.probability >= .5).astype(int)
            regime_rows.append({"regime": regime, "matured_rows": len(subset),
                "accuracy": accuracy_score(subset.actual, predicted),
                "f1": f1_score(subset.actual, predicted, zero_division=0),
                "brier_score": brier_score_loss(subset.actual, subset.probability)})
        st.dataframe(pd.DataFrame(regime_rows).style.format({"accuracy": "{:.3f}", "f1": "{:.3f}",
            "brier_score": "{:.3f}"}), hide_index=True, width="stretch")
        selective = selective_metrics(test_p, test_y, abstain["confidence_threshold"])
        predictions = pd.DataFrame({name: value["probability"] for name, value in report["test_predictions"].items() if name != "Majority baseline"}, index=x_test.index)
        disagreement = model_disagreement(predictions)
        st.metric("Mean model disagreement (test probability std.)", number(float(disagreement.mean())))
        st.subheader("Validation-selected abstention and final test")
        st.dataframe(pd.DataFrame([{"Confidence margin cutoff": abstain["confidence_threshold"],
            "Validation F1": abstain["validation_f1"], "Test coverage": selective["coverage"],
            "Accepted test accuracy": selective["accuracy"], "Selective risk": selective["selective_risk"],
            "Test F1": selective["f1"], "Test Brier": selective["brier_score"]}]).style.format(
                {"Confidence margin cutoff": "{:.3f}", "Validation F1": "{:.3f}", "Test coverage": "{:.1%}",
                 "Accepted test accuracy": "{:.3f}", "Selective risk": "{:.3f}", "Test F1": "{:.3f}", "Test Brier": "{:.3f}"}),
            hide_index=True, width="stretch")
        st.subheader("Strategy comparison on final test period")
        training_majority = int(y_train.mean() >= .5)
        strategy = compare_reliability_strategies(market.frame, x_test.index, test_p.to_numpy(),
            confidence_threshold=abstain["confidence_threshold"], training_majority=training_majority,
            drift_scores=test_drift, psi_threshold=drift_fit["psi_threshold"])
        st.dataframe(strategy.style.format({"prediction_coverage": "{:.1%}", "total_return": "{:.2%}",
            "annualized_volatility": "{:.2%}", "sharpe": "{:.2f}", "max_drawdown": "{:.2%}",
            "transaction_cost_fraction": "{:.2%}"}), hide_index=True, width="stretch")
        st.caption("Abstention and drift cutoffs come from validation only. Strategy returns use next-open fills and the selected final test rows. Accuracy and strategy returns answer different questions.")
        st.subheader("Validation error-linked drift threshold")
        st.write(drift_fit)
    except Exception as exc:
        st.error(f"Reliability diagnostics could not run: {exc}")


def render_explainability(market) -> None:
    title("RESEARCH / ATTRIBUTION", "Explainable AI", "Inspect a historical out-of-sample prediction and the model features that contributed to it.")
    if market is None or market.frame.empty or len(market.frame) < 400:
        st.info("Load at least 400 sessions for the chronological model explanation workflow.")
        return
    try:
        features, _, table, report, fitted, split = _model_inputs(market.frame)
        x_train, _, x_val, _, x_test, _ = split
        validation_selected = report["selected_model_by_validation_f1"]
        model_names = list(report["validation_predictions"])
        chosen = st.selectbox("Model to explain", model_names,
            index=model_names.index(validation_selected), key="explain_model")
        model = fitted["models"][chosen]
        fit_end = int(len(features) * .8) - 1
        background = features.iloc[:fit_end]
        if x_test.empty:
            st.info("No final holdout rows are available for explanation.")
            return
        index = st.selectbox("Historical test prediction", list(x_test.index),
                             format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"))
        selected = features.loc[[index]]
        explanation = explain_local(model, background, selected, model_name=chosen)
        st.caption(f"Model selected using validation F1: {chosen} · explanation method: {explanation.method} · output: {explanation.output_units}")
        a, b, c = st.columns(3)
        a.metric("Model output", number(explanation.model_output, 4))
        b.metric("Base value", number(explanation.base_value, 4))
        c.metric("Additivity error", number(explanation.additivity_error) if explanation.additivity_error is not None else "Not additive")
        contributions = explanation.contributions.sort_values(key=lambda series: series.abs(), ascending=True).tail(12)
        chart = go.Figure(go.Bar(x=contributions.values, y=contributions.index, orientation="h",
            marker_color=[COLORS["teal"] if value >= 0 else COLORS["red"] for value in contributions.values]))
        chart.update_xaxes(title=f"Contribution ({explanation.output_units})")
        st.plotly_chart(style_plot(chart, 420), width="stretch", key="explain_local")
        if explanation.additivity_error is not None:
            st.subheader("Local additive waterfall")
            waterfall = waterfall_components(explanation, top_n=12)
            waterfall_figure = go.Figure(go.Waterfall(
                x=waterfall["feature"], measure=waterfall["measure"], y=waterfall["value"],
                connector={"line": {"color": COLORS["muted"]}},
                increasing={"marker": {"color": COLORS["green"]}},
                decreasing={"marker": {"color": COLORS["red"]}},
                totals={"marker": {"color": COLORS["blue"]}},
            ))
            waterfall_figure.update_yaxes(title=explanation.output_units)
            waterfall_figure.update_xaxes(tickangle=-35)
            st.plotly_chart(style_plot(waterfall_figure, 380), width="stretch", key="explain_waterfall")
        else:
            st.caption("This model's one-feature perturbations are nonadditive, so a waterfall would imply a false sum.")
        st.subheader("Plain-English contribution summary")
        for line in plain_english_explanation(explanation):
            st.write("• " + line)
        st.caption("These are fitted-model attributions, not causal effects. Logistic fallback values are exact log-odds terms. Tree perturbation fallback values, when used, are nonadditive probability deltas.")
        if st.button("Calculate global test importance", type="primary"):
            with st.spinner("Calculating absolute local attributions on test rows…"):
                global_values, method = global_importance(model, background, x_test, model_name=chosen, max_rows=80)
            st.session_state["global_explanation"] = (global_values, method, chosen, market.ticker)
        if "global_explanation" in st.session_state:
            global_values, method, global_model, _ = st.session_state["global_explanation"]
            if global_model == chosen:
                st.subheader("Global mean absolute contribution")
                st.caption(f"Method: {method}; first 80 chronological test rows at most.")
                top = global_values.head(15).sort_values("mean_absolute_contribution")
                st.plotly_chart(style_plot(px.bar(top, x="mean_absolute_contribution", y="feature", orientation="h"), 390),
                                width="stretch", key="explain_global")
        st.dataframe(table, hide_index=True, width="stretch")
    except Exception as exc:
        st.error(f"Explanation could not be calculated: {exc}")


def render_stress(start: date, end: date) -> None:
    title("SIMULATION / PORTFOLIO RISK", "Black Swan Simulator",
          "Stress a reproducible synthetic portfolio with seeded return paths." if PUBLIC_DEMO
          else "Replay observed stress windows or layer transparent hypothetical shocks on sampled return paths.")
    symbols = list(EQUITY_TICKERS)
    tickers = st.multiselect("Portfolio assets", symbols, default=symbols[:3], key="stress_assets")
    if not tickers:
        st.info("Select one or more assets.")
        return
    try:
        with st.spinner("Loading adjusted daily prices for the selected portfolio…"):
            close = pd.concat([_cached_adjusted(ticker, start, end).Close.rename(ticker) for ticker in tickers], axis=1)
        returns = close.pct_change().dropna(how="any")
        if len(returns) < 40:
            st.warning("At least 40 aligned return observations are needed for stress simulation.")
            return
        default_weights = np.repeat(1 / len(returns.columns), len(returns.columns))
        allocation = {}
        cols = st.columns(len(returns.columns))
        for position, ticker in enumerate(returns.columns):
            allocation[ticker] = cols[position].number_input(f"{ticker} weight", 0.0, 1.0,
                float(default_weights[position]), .01, key=f"stress_weight_{ticker}")
        if sum(allocation.values()) <= 0:
            st.error("At least one portfolio weight must be positive.")
            return
        weights = pd.Series(allocation, dtype=float) / sum(allocation.values())
        left, right = st.columns(2)
        scenario_modes = ["Monte Carlo / bootstrap"] if PUBLIC_DEMO else ["Monte Carlo / bootstrap", "Historical replay"]
        scenario = left.selectbox("Scenario mode", scenario_modes)
        method = right.selectbox("Return-path method", ["block_bootstrap", "historical_bootstrap", "correlated_normal"])
        if scenario == "Historical replay":
            available = []
            for name, (begin, finish) in HISTORICAL_SCENARIOS.items():
                window = returns.loc[begin:finish]
                if not window.empty:
                    available.append(name)
            if available:
                selected_scenario = st.selectbox("Observed event window", available)
                begin, finish = HISTORICAL_SCENARIOS[selected_scenario]
                result = historical_scenario(returns, weights, begin, finish)
                st.metric("Observed portfolio return", percent(result["total_return"]),
                          f"{result['observations']} observed sessions")
                st.metric("Observed max drawdown", percent(result["max_drawdown"]))
                st.dataframe(result["asset_loss_contributions"].rename("Cumulative loss contribution").to_frame(), width="stretch")
                st.line_chart((1 + result["daily_returns"]).cumprod(), height=260)
                st.caption("This is a replay of prices present in the selected dataset. A scenario appears only if data covers its dates.")
            else:
                st.info("No supported event window overlaps the selected bars.")
            return
        controls = st.columns(4)
        horizon = int(controls[0].number_input("Sessions", 1, 504, 21))
        simulations = int(controls[1].number_input("Simulation paths", 100, 20_000, 3000, 100))
        seed = int(controls[2].number_input("Random seed", 0, 2_147_483_647, 17))
        crash = controls[3].selectbox("Broad market shock", [0, -10, -20, -30, -50], format_func=lambda value: f"{value}%") / 100
        shock_cols = st.columns(4)
        bank_decline = shock_cols[0].slider("Banking decline", 0, 50, 0, format="%d%%") / 100
        tech_decline = shock_cols[1].slider("Technology decline", 0, 50, 0, format="%d%%") / 100
        rate_bps = shock_cols[2].slider("Rate shock assumption (bps)", -300, 500, 0, 25)
        rate_sensitivity = shock_cols[3].slider("Equity response per +100 bps", 0, 10, 3, format="%d%%") / 100
        more = st.columns(3)
        vol_multiplier = more[0].slider("Volatility multiplier", 1.0, 4.0, 1.0, .1)
        liquidity_bps = more[1].slider("One-time liquidity cost (bps)", 0, 1000, 0, 10)
        corr_stress = more[2].slider("Correlation blend toward +1", 0.0, 1.0, 0.0, .05) if method == "correlated_normal" else 0.0
        shocks = {}
        banks = {"HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"}
        tech = {"TCS.NS", "INFY.NS"}
        rate_impact = -(rate_bps / 100) * rate_sensitivity
        for ticker in returns.columns:
            sector = bank_decline if ticker in banks else tech_decline if ticker in tech else 0.0
            shocks[ticker] = (1 + crash) * (1 - sector) * (1 + rate_impact) - 1
        loss_cutoff = st.slider("Terminal loss threshold", 0, 90, 10, format="%d%%") / 100
        current_inputs = {"weights": weights.to_dict(), "shocks": shocks, "method": method,
            "simulations": simulations, "horizon": horizon, "seed": seed,
            "volatility_multiplier": vol_multiplier, "liquidity_cost_bps": liquidity_bps,
            "correlation_stress": corr_stress, "loss_cutoff": loss_cutoff}
        input_signature = json.dumps(current_inputs, sort_keys=True)
        if st.session_state.get("stress_input_signature") not in (None, input_signature):
            st.session_state.pop("stress_result", None)
            st.session_state.pop("stress_baseline", None)
            st.session_state.pop("stress_inputs", None)
            st.session_state["stress_input_signature"] = input_signature
            st.info("Stress inputs changed. Run the simulation again to refresh the displayed results.")
        if st.button("Run stress simulation", type="primary"):
            try:
                result = simulate_stress(returns, weights, simulations=simulations, horizon=horizon,
                    method=method, seed=seed, shocks=shocks if any(value != 0 for value in shocks.values()) else None,
                    volatility_multiplier=vol_multiplier, additional_cost_bps=float(liquidity_bps),
                    correlation_stress=float(corr_stress))
                baseline = simulate_stress(returns, weights, simulations=simulations, horizon=horizon,
                    method=method, seed=seed)
                st.session_state["stress_result"] = result
                st.session_state["stress_baseline"] = baseline
                st.session_state["stress_inputs"] = current_inputs
                st.session_state["stress_input_signature"] = input_signature
            except Exception as exc:
                st.error(f"Stress run could not complete: {exc}")
        result = st.session_state.get("stress_result")
        if result is None:
            st.caption("Bank, technology, and interest-rate inputs apply explicit initial-session return shocks. The +100 bps sensitivity is a user assumption, not an estimated causal rate model.")
            return
        cards = st.columns(6)
        cards[0].metric("VaR loss", percent(result.var_loss))
        cards[1].metric("CVaR loss", percent(result.cvar_loss))
        cards[2].metric("Probability of loss", percent(result.probability_loss))
        cards[3].metric("Median max drawdown", percent(float(np.median(result.max_drawdowns))))
        cards[4].metric("Median recovery", number(float(np.nanmedian(result.recovery_sessions))) + " sessions")
        cards[5].metric(f"P(loss > {loss_cutoff:.0%})", percent(float(np.mean(result.simulated_returns < -loss_cutoff))))
        extremes = st.columns(2)
        extremes[0].metric("Worst terminal path", percent(float(np.min(result.simulated_returns))))
        extremes[1].metric("Worst path drawdown", percent(float(np.min(result.max_drawdowns))))
        baseline = st.session_state.get("stress_baseline")
        if baseline is not None:
            st.subheader("Base versus configured stress")
            comparison = pd.DataFrame([
                {"Scenario": "Historical-return base", "VaR loss": baseline.var_loss,
                 "CVaR loss": baseline.cvar_loss, "Probability loss": baseline.probability_loss,
                 "Median max drawdown": float(np.median(baseline.max_drawdowns))},
                {"Scenario": "Configured hypothetical stress", "VaR loss": result.var_loss,
                 "CVaR loss": result.cvar_loss, "Probability loss": result.probability_loss,
                 "Median max drawdown": float(np.median(result.max_drawdowns))},
            ])
            st.dataframe(comparison.style.format({column: "{:.2%}" for column in comparison.columns if column != "Scenario"}),
                         hide_index=True, width="stretch")
        dist = px.histogram(pd.DataFrame({"Terminal return": result.simulated_returns * 100}),
                            x="Terminal return", nbins=60, color_discrete_sequence=[COLORS["teal"]])
        dist.add_vline(x=result.var_loss * 100, line_dash="dash", line_color=COLORS["red"], annotation_text="VaR loss")
        st.plotly_chart(style_plot(dist, 320), width="stretch", key="stress_distribution")
        fan = go.Figure()
        for column, label in (("p05", "5th percentile"), ("p25", "25th percentile"), ("median", "Median"),
                              ("p75", "75th percentile"), ("p95", "95th percentile")):
            fan.add_trace(go.Scatter(x=result.fan_chart.session, y=result.fan_chart[column], name=label))
        fan.update_yaxes(title="Portfolio value / initial value")
        st.plotly_chart(style_plot(fan, 350), width="stretch", key="stress_fan")
        st.subheader("Asset-level expected loss contributions")
        st.dataframe(result.asset_contributions.rename("Expected loss contribution").to_frame(), width="stretch")
        st.subheader("Portfolio weights and linear historical loss attribution")
        before, after = st.columns(2)
        before.plotly_chart(style_plot(px.pie(values=weights.values, names=weights.index, hole=.55,
            title="Portfolio allocation"), 310), width="stretch", key="stress_alloc_before")
        after_contrib = result.asset_contributions.reindex(weights.index).fillna(0)
        after.plotly_chart(style_plot(px.bar(x=after_contrib.index, y=after_contrib.values,
            labels={"x": "Asset", "y": "Linear loss estimate"}, title="Historical mean loss contribution estimate"), 310),
            width="stretch", key="stress_alloc_after")
        st.dataframe(sensitivity_table(weights.to_numpy(), list(weights.index)), hide_index=True, width="stretch")
        export = pd.DataFrame({"baseline_terminal_return": baseline.simulated_returns if baseline is not None else np.nan,
            "stress_terminal_return": result.simulated_returns,
            "baseline_max_drawdown": baseline.max_drawdowns if baseline is not None else np.nan,
            "stress_max_drawdown": result.max_drawdowns}).to_csv(index=False).encode()
        st.download_button("Download simulated outcomes CSV", export, "quantscope_stress_outcomes.csv", "text/csv")
        st.caption(f"Method: {result.method} · seed {result.seed} · {result.horizon} sessions · {simulations:,} paths. These conditional simulations are not forecasts; volatility scaling is applied to centered log returns, and the crisis shock is applied once at the start.")
    except Exception as exc:
        st.error(f"Stress analysis could not run: {exc}")


def render_news(start: date, end: date) -> None:
    title("RESEARCH / NEWS", "Financial News Intelligence", "Import timestamped, provenance-aware headlines and compare sentiment features without inventing history.")
    st.warning("No news source is configured. Historical sentiment results require a licensed CSV with publication timestamps and source provenance.")
    st.session_state.pop("news_current", None)
    uploaded = st.file_uploader("News CSV", type="csv", help="Required: headline,published_at,ticker,source. Optional: source_url,retrieved_at.")
    timezone_name = st.text_input("Timezone for naive publication timestamps", "Asia/Kolkata")
    if uploaded is None:
        st.code("headline,published_at,ticker,source,source_url,retrieved_at", language="csv")
        return
    try:
        news = import_news_csv(uploaded.getvalue(), source_timezone=timezone_name)
        if PUBLIC_DEMO:
            demo_symbols = set(DEFAULT_TICKERS.values())
            unsupported = sorted(set(news.ticker) - demo_symbols)
            if unsupported:
                st.error("The public demo aligns uploads only to DEMO_EQ_A through DEMO_EQ_F or DEMO_INDEX. It does not request real company price data.")
                return
        ticker = st.selectbox("Company", sorted(news.ticker.unique()))
        company_news = news.loc[news.ticker.eq(ticker)].copy()
        analyzed = analyze_headlines(company_news)
        upload_signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
        left, right = st.columns([1, 1])
        left.metric("Imported headlines", len(analyzed))
        left.caption("Default classifier is an explainable lexicon baseline, not a finance-trained model.")
        finbert_available = (not PUBLIC_DEMO and find_spec("transformers") is not None
                             and find_spec("torch") is not None)
        if finbert_available and right.button("Run optional FinBERT on imported headlines", type="primary"):
            with st.spinner("Loading the optional CPU model on explicit request…"):
                try:
                    analyzed = analyze_headlines(company_news, FinBertSentiment())
                    st.session_state["news_analyzed"] = (upload_signature, ticker, analyzed)
                except Exception as exc:
                    st.error(f"FinBERT unavailable: {exc}")
        elif PUBLIC_DEMO:
            right.caption("This hosted demo uses the transparent lexicon baseline. It does not download a language model or provide sample headlines.")
        else:
            right.caption("FinBERT is optional; install the `nlp` extra to enable the CPU model.")
        cached_news = st.session_state.get("news_analyzed")
        if cached_news and cached_news[0] == upload_signature and cached_news[1] == ticker:
            analyzed = cached_news[2]
        try:
            bars = _cached_adjusted(ticker, start, end)
        except Exception as exc:
            st.error(f"Company price history unavailable for session alignment: {exc}")
            return
        aligned = align_news_to_sessions(analyzed, bars.index, as_of=bars.index[-1])
        if aligned.empty:
            st.info("No imported headlines are available by the selected market cutoff.")
            return
        st.session_state["news_current"] = {"signature": upload_signature, "ticker": ticker,
            "observations": len(aligned), "classifier": ", ".join(sorted(aligned.classifier.unique())),
            "last_publication": str(aligned.published_at.max()), "source_count": int(aligned.source.nunique())}
        daily = aligned.groupby("session_date").agg(headline_count=("headline", "size"),
            mean_sentiment=("sentiment_score", "mean")).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=daily.session_date, y=daily.headline_count, name="Headline volume", opacity=.5))
        fig.add_trace(go.Scatter(x=daily.session_date, y=daily.mean_sentiment, name="Mean sentiment", yaxis="y2"))
        fig.update_layout(yaxis=dict(title="Headline count"), yaxis2=dict(title="Sentiment score", overlaying="y", side="right", range=[-1, 1]))
        st.plotly_chart(style_plot(fig, 340), width="stretch", key="news_sentiment_timeline")
        st.dataframe(aligned[["headline", "published_at", "ticker", "source", "session_date",
                              "sentiment", "sentiment_score", "classifier"]], hide_index=True, width="stretch")
        impact = event_impact(aligned, {ticker: bars.Close}, as_of=bars.index[-1])
        st.subheader("Matured event outcomes")
        if impact.empty:
            st.info("Forward returns are shown only after their outcome session is available; no imported event has matured yet.")
        else:
            st.dataframe(impact, hide_index=True, width="stretch")
        st.download_button("Download aligned sentiment CSV", dataframe_csv(aligned, index=False),
                           f"{ticker.lower()}_aligned_sentiment.csv", "text/csv")
        if len(bars) >= 100 and st.button("Run Models A, B and C on imported sentiment", type="primary"):
            try:
                technical = technical_features(bars).replace([np.inf, -np.inf], np.nan).dropna()
                target = (bars.Close.shift(-1) > bars.Close).where(
                    bars.Close.shift(-1).notna()).astype(float).rename("up_next")
                sentiment_features = sentiment_features_for_ticker(bars.index, aligned, ticker).drop(columns="ticker")
                target = target.reindex(technical.index)
                sentiment_features = sentiment_features.reindex(technical.index)
                comparison, details = evaluate_news_feature_sets(technical, sentiment_features, target)
                st.session_state["news_model_comparison"] = (upload_signature, comparison)
            except Exception as exc:
                st.error(f"Sentiment model comparison unavailable: {exc}")
        stored_comparison = st.session_state.get("news_model_comparison")
        if stored_comparison and stored_comparison[0] == upload_signature:
            st.subheader("Out-of-sample A/B/C comparison")
            st.dataframe(stored_comparison[1].style.format({column: "{:.3f}" for column in
                stored_comparison[1].columns if column != "model"}), hide_index=True, width="stretch")
            st.caption("A uses technical features; B uses timestamp-aligned sentiment features; C uses both. Validation rows are diagnostic; the terminal test block is evaluated separately after a boundary purge.")
        st.caption("News is assigned to the same session only when published by 15:30 Asia/Kolkata; later headlines move to the next available session. Headline associations and sentiment do not establish price causation.")
    except Exception as exc:
        st.error(f"News ingestion failed: {exc}")


def render_research_reports(market, start: date, end: date) -> None:
    title("REPORTS / EXPORT", "Research Reports", "Download a reproducible PDF or spreadsheet-safe fact register from loaded data and completed research runs.")
    sections: dict[str, object] = {"metadata": {"tickers": [market.ticker] if market else [],
        "start_date": str(start), "end_date": str(end)},
        "limitations": ["Historical descriptive analytics are not forecasts.",
            "No historical sentiment score is supplied unless a licensed timestamped CSV was imported.",
            "Stress paths are conditional simulations and depend on model assumptions."]}
    if market is not None and not market.frame.empty:
        returns = market.frame.Close.pct_change().dropna()
        wealth = (1 + returns).cumprod()
        sections["performance"] = {"total_return": float(wealth.iloc[-1] - 1),
            "max_drawdown": float((wealth / wealth.cummax() - 1).min()),
            "observations": int(len(returns)), "source": market.source}
        sections["dataset_coverage"] = {"first_date": str(market.frame.index[0].date()),
            "last_date": str(market.frame.index[-1].date()), "sessions": len(market.frame)}
        if len(market.frame) >= 400 and st.button("Add chronological ML comparison to report"):
            try:
                _, _, table, report_result, _, split = _model_inputs(market.frame)
                x_train, _, x_val, y_val, _, _ = split
                chosen = report_result["selected_model_by_validation_f1"]
                predictions = report_result["validation_predictions"][chosen]
                threshold = select_abstention_threshold(
                    pd.Series(predictions["probability"], index=x_val.index),
                    pd.Series(predictions["actual"], index=x_val.index))
                signature = hashlib.sha256(pd.util.hash_pandas_object(
                    market.frame, index=True).values.tobytes()).hexdigest()
                test_predictions = report_result["test_predictions"][chosen]
                test_brier = brier_score_loss(test_predictions["actual"], test_predictions["probability"])
                st.session_state["report_model_data"] = {"signature": signature, "table": table,
                    "reliability": {"state": "Validation threshold selected", "selected_model": chosen,
                        "validation_abstention_threshold": threshold["confidence_threshold"],
                        "training_rows": len(x_train), "test_f1": report_result["test"][chosen]["f1"],
                        "test_brier_score": test_brier}}
            except Exception as exc:
                st.error(f"Model diagnostics could not be added: {exc}")
        stored_models = st.session_state.get("report_model_data")
        signature = hashlib.sha256(pd.util.hash_pandas_object(market.frame, index=True).values.tobytes()).hexdigest()
        if stored_models and stored_models["signature"] == signature:
            sections["model_comparison"] = stored_models["table"]
            sections["reliability"] = stored_models["reliability"]
    else:
        sections["performance"] = None
    engine = st.session_state.get("replay_engine")
    if engine is not None:
        sections["replay_leaderboard"] = engine.summary()
        sections["replay_session"] = {"session_id": engine.session_id,
            "current_date": str(engine.current_date.date()), "trades": len(engine.trades)}
    if "stress_inputs" in st.session_state:
        sections["stress_configuration"] = st.session_state["stress_inputs"]
        result = st.session_state.get("stress_result")
        if result is not None:
            sections["stress_results"] = {"VaR loss": result.var_loss, "CVaR loss": result.cvar_loss,
                "probability loss": result.probability_loss, "seed": result.seed}
            baseline = st.session_state.get("stress_baseline")
            if baseline is not None:
                sections["stress_base_results"] = {"VaR loss": baseline.var_loss,
                    "CVaR loss": baseline.cvar_loss, "probability loss": baseline.probability_loss}
    news_facts = st.session_state.get("news_current")
    if news_facts:
        sections["metadata"]["tickers"] = list(dict.fromkeys(
            [*sections["metadata"]["tickers"], news_facts["ticker"]]))
        sections["sentiment"] = {"historical_data_available": True,
            "observations": news_facts["observations"], "ticker": news_facts["ticker"],
            "classifier": news_facts["classifier"], "source_count": news_facts["source_count"],
            "last_publication": news_facts["last_publication"]}
    explanation_facts = st.session_state.get("global_explanation")
    if explanation_facts:
        global_values, method, model_name, explanation_ticker = explanation_facts
        if market is None or explanation_ticker == market.ticker:
            sections["explainability"] = {"model": model_name, "method": method,
                "ticker": explanation_ticker, "top_features": global_values.head(10).to_dict(orient="records")}
    report = build_research_report(sections)
    st.subheader("Generated factual summary")
    for line in report.summary:
        st.write("• " + line)
    st.caption("A report contains only the data and run results currently loaded in this browser session. Missing sections remain unavailable.")
    st.download_button("Download PDF report", report_pdf(report), "quantscope_research_report.pdf", "application/pdf", type="primary")
    st.download_button("Download CSV fact register", report_csv(report), "quantscope_research_report.csv", "text/csv")
