"""QuantScope interactive Streamlit application."""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from quantscope.analytics.indicators import rsi, technical_features
from quantscope.analytics.metrics import beta, daily_returns, performance_metrics
from quantscope.analytics.portfolio import (efficient_frontier, monte_carlo_portfolios, optimize_portfolio,
                                            portfolio_returns, portfolio_summary)
from quantscope.backtesting.engine import run_backtest
from quantscope.backtesting.strategies import (buy_and_hold, momentum_strategy,
                                                moving_average_crossover,
                                                rsi_mean_reversion,
                                                walk_forward_ml_signal)
from quantscope.config import BENCHMARK_TICKER, DEFAULT_TICKERS, EQUITY_TICKERS, PUBLIC_DEMO
from quantscope.data.market_data import MarketData
from quantscope.dashboard.components import (COLORS, PLOT_LAYOUT, adaptive_date_axis, format_inr, metric_grid,
                                             money, number, percent, style_plot, title)
from quantscope.dashboard.onboarding import render_glossary, render_guided_tour
from quantscope.dashboard.sessions import ensure_public_session_token, load_public_replay
from quantscope.dashboard.research_pages import (render_explainability, render_human_vs_ai,
    render_news, render_reliability, render_research_reports, render_stress, render_time_machine)
from quantscope.dashboard.ui import (beginner_mode, cached_market_data, default_history,
    instrument_name, render_market_context, render_period_context)
from quantscope.ml.pipeline import (evaluate_models, feature_importance, make_dataset,
                                    latest_direction_probability, walk_forward_validation)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
st.set_page_config(page_title="QuantScope | Market Intelligence", page_icon=None,
                   layout="wide", initial_sidebar_state="auto")

APP_CSS = """
<style>
.stApp { background: #080d16; }
html, body { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
h1, h2, h3 { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; letter-spacing: -.025em; }
h1 { font-size: clamp(1.9rem, 3.2vw, 2.55rem) !important; line-height: 1.12 !important; }
h2 { font-size: clamp(1.3rem, 2vw, 1.65rem) !important; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px !important; width: 100%; }
[data-testid="stSidebar"] { background: #0d1421; border-right: 1px solid #1e293b; }
.qs-kicker { color: #2dd4bf; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
.qs-subtitle { color: #a7b4c5; margin-top: -.45rem; margin-bottom: 1.1rem; line-height: 1.55; }
.qs-hero { background: linear-gradient(135deg, #111b2b 0%, #142338 100%); border: 1px solid #25344a; border-radius: 18px; padding: clamp(1.15rem, 3vw, 2.1rem); }
.qs-hero h1 { margin: .35rem 0 .6rem; }
.qs-hero p { color: #a7b4c5; margin: 0; max-width: 60rem; line-height: 1.55; }
.qs-practice { color: #cbd5e1; font-size: .9rem; }
.qs-practice strong { color: #5eead4; }
.qs-feature-copy { color: #a7b4c5; min-height: 3.2rem; line-height: 1.5; }
.stButton > button, .stPageLink a { min-height: 2.75rem; border-radius: .7rem; transition: border-color .15s ease, background-color .15s ease; }
.stButton > button:focus-visible, a:focus-visible, input:focus-visible, button:focus-visible { outline: 3px solid #2dd4bf !important; outline-offset: 2px !important; }
.stButton > button:hover { border-color: #2dd4bf; }
@media (max-width: 600px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding-top: 1rem; padding-left: .85rem; padding-right: .85rem; }
  .qs-hero { border-radius: 14px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior: auto !important; transition-duration: .01ms !important; animation-duration: .01ms !important; }
}
</style>
<span aria-hidden="true" style="display:none">QuantScope theme</span>
"""

def render_overview(market: MarketData | None = None) -> None:
    title("OVERVIEW / MARKET", "Market Overview", "See how a selected instrument moved across the chosen history window.")
    if market is None:
        market, _, _ = render_market_context("market-overview")
    if market is None or market.frame.empty:
        st.info("Market bars are unavailable for this selection. Try another instrument or upload permitted price history.")
        return
    bars = market.frame
    close = bars["Close"]
    returns = daily_returns(close)
    stats = performance_metrics(returns)
    delta = close.iloc[-1] / close.iloc[-2] - 1 if len(close) > 1 else float("nan")
    metric_grid([
        ("Latest price", format_inr(float(close.iloc[-1])),
         (percent(delta) + " today") if np.isfinite(delta) else None,
         "Most recent close in this selected price history."),
        ("Period return", percent(float(stats["total_return"])), None,
         "The compounded price change over the selected period."),
        ("Annualized volatility", percent(float(stats["annualized_volatility"])), None,
         "How widely daily returns varied, scaled to a one-year estimate."),
        ("Largest decline from a peak", percent(float(stats["max_drawdown"])), None,
         "The largest percentage drop from an earlier peak in this sample."),
    ])
    st.caption(f"{len(bars):,} daily sessions · data through {bars.index[-1]:%d %b %Y}")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.76, .24], vertical_spacing=.035)
    fig.add_trace(go.Candlestick(x=bars.index, open=bars.Open, high=bars.High, low=bars.Low, close=bars.Close,
        name=instrument_name(market.ticker), increasing_line_color=COLORS["green"], decreasing_line_color=COLORS["red"],
        increasing_fillcolor=COLORS["green"], decreasing_fillcolor=COLORS["red"]), row=1, col=1)
    for window, color in ((20, COLORS["teal"]), (50, COLORS["blue"])):
        fig.add_trace(go.Scatter(x=bars.index, y=close.rolling(window).mean(), name=f"MA {window}",
                                 line=dict(color=color, width=1.5)), row=1, col=1)
    fig.add_trace(go.Bar(x=bars.index, y=bars.Volume, name="Volume", marker_color="rgba(129,140,248,.42)"), row=2, col=1)
    fig.update_layout(**PLOT_LAYOUT, height=520, xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.04, x=1, xanchor="right"), hovermode="x unified")
    st.plotly_chart(fig, width="stretch", key="overview_price_chart")
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Compounded performance")
        perf = (1 + returns).cumprod() - 1
        f = go.Figure(go.Scatter(x=perf.index, y=perf * 100, name="Cumulative return",
            fill="tozeroy", line=dict(color=COLORS["teal"], width=2), fillcolor="rgba(72,215,193,.10)"))
        f.update_yaxes(title="Return (%)")
        st.plotly_chart(style_plot(f, 270), width="stretch", key="overview_cumulative")
    with right:
        st.subheader("Recent sessions")
        table = bars.tail(8).iloc[::-1]
        st.dataframe(table.style.format({column: format_inr for column in ("Open", "High", "Low", "Close")}),
                     width="stretch", height=270)
    st.caption(f"Source: {market.source} · Price adjustments follow the selected data source.")


def render_stock(market: MarketData | None = None) -> None:
    title("OVERVIEW / INSTRUMENT", "Stock Explorer", "Explore price movement, common indicators, and historical risk for one instrument.")
    if market is None:
        market, _, _ = render_market_context("stock-explorer")
    if market is None or market.frame.empty:
        st.info("Choose an instrument and load its price history to begin.")
        return
    bars = market.frame
    close, returns = bars.Close, daily_returns(bars.Close)
    stats = performance_metrics(returns)
    benchmark = None
    try:
        if market.ticker != BENCHMARK_TICKER:
            benchmark = cached_market_data(BENCHMARK_TICKER, bars.index[0].date(), bars.index[-1].date(), 0)
    except Exception:
        pass
    b = beta(returns, daily_returns(benchmark.frame.Close)) if benchmark is not None and not benchmark.frame.empty else float("nan")
    metric_grid([
        ("Annual return (CAGR)", percent(float(stats["cagr"])), None,
         "A compounded yearly rate based on the selected historical window."),
        ("Volatility", percent(float(stats["annualized_volatility"])), None,
         "A measure of how much daily returns varied; it is not the chance of a loss."),
        ("Sharpe ratio", number(float(stats["sharpe"])), None,
         "Historical return above the default zero cash rate, divided by volatility."),
        ("Sortino ratio", number(float(stats["sortino"])), None,
         "Historical return relative to downside variation."),
        ("Beta vs benchmark", number(b), None,
         "Historical co-movement with the selected market index; it can change over time."),
        ("95% CVaR", percent(float(stats["historical_cvar"])), None,
         "Average daily loss among observations at or beyond the 5th-percentile loss cutoff."),
    ])
    features = technical_features(bars)
    panels = st.tabs(["Price and trend", "Momentum", "Historical statistics"])
    with panels[0]:
        f = go.Figure()
        f.add_trace(go.Scatter(x=bars.index, y=close, name="Close", line=dict(color=COLORS["teal"], width=2)))
        for window, color in ((20, COLORS["blue"]), (50, COLORS["amber"])):
            f.add_trace(go.Scatter(x=bars.index, y=close.rolling(window).mean(), name=f"{window}-session average",
                                   line=dict(color=color, width=1.2)))
        f.update_yaxes(title="Price (₹)")
        st.plotly_chart(style_plot(f, 350), width="stretch", key="stock_price")
        vol = go.Figure(go.Scatter(x=features.index, y=features.volatility_20d * 100, name="20-session volatility",
                                   line=dict(color=COLORS["amber"], width=1.5), fill="tozeroy"))
        vol.update_yaxes(title="Annualized volatility (%)")
        st.plotly_chart(style_plot(vol, 260), width="stretch", key="stock_volatility")
    with panels[1]:
        st.caption("RSI compares recent average gains and losses on a 0–100 scale. It describes momentum; it is not a buy or sell signal by itself.")
        rf = go.Figure(go.Scatter(x=bars.index, y=rsi(close), name="RSI (14 sessions)", line=dict(color=COLORS["teal"], width=1.7)))
        rf.add_hline(y=70, line_dash="dot", line_color=COLORS["red"])
        rf.add_hline(y=30, line_dash="dot", line_color=COLORS["green"])
        rf.update_yaxes(range=[0, 100], title="Relative Strength Index")
        st.plotly_chart(style_plot(rf, 330), width="stretch", key="stock_rsi")
    with panels[2]:
        metric_rows = [{"Statistic": k.replace("_", " ").title(), "Value": v} for k, v in stats.items()]
        st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")
    csv = bars.reset_index().to_csv(index=False).encode()
    st.download_button("Download adjusted OHLCV CSV", csv, f"{market.ticker.lower()}_ohlcv.csv", "text/csv")


def _model_lab_inputs(bars: pd.DataFrame):
    """Keep model fits in the current browser session across UI-only reruns."""
    digest = __import__("hashlib").sha256(
        pd.util.hash_pandas_object(bars, index=True).values.tobytes()).hexdigest()
    cached = st.session_state.get("qs_model_lab_cache")
    if cached and cached[0] == digest:
        return cached[1:]
    features, target = make_dataset(bars)
    table, report, fitted = evaluate_models(features, target)
    chosen = report["selected_model_by_validation_f1"]
    wf = walk_forward_validation(features, target, model_name=chosen)
    latest = latest_direction_probability(bars, chosen)
    value = (features, target, table, report, fitted, wf, latest)
    st.session_state["qs_model_lab_cache"] = (digest, *value)
    return value


def render_ml(market: MarketData | None = None) -> None:
    title("AI RESEARCH / MODEL TESTS", "Machine Learning Lab", "See how simple models perform on later price observations, with the data split kept in time order.")
    if market is None:
        market, _, _ = render_market_context("machine-learning")
    if market is None or market.frame.empty:
        st.info("Choose an instrument and load its history to compare the models.")
        return
    bars = market.frame
    if len(bars) < 400:
        st.warning("Model comparisons need more history. Load at least 400 daily sessions, typically around two years or more.")
        return
    st.caption("Simple explanation: each row uses information available by that close and asks whether the next close is higher. Earlier dates train the model; a later block checks it.")
    try:
        with st.spinner("Engineering causal features and evaluating chronological splits…"):
            features, target, table, report, fitted, wf, latest_probability = _model_lab_inputs(bars)
            chosen = report["selected_model_by_validation_f1"]
        if beginner_mode():
            with st.expander("How to read the model scores", expanded=True):
                st.markdown("**Accuracy** is the share of all guesses that matched. **Precision** asks how often predicted ups were up. **Recall** asks how many actual ups were found. **F1** balances precision and recall. A probability is a model score, not a guaranteed chance of profit.")
        st.subheader("Validation and final holdout")
        validation_columns = ["model", "validation_accuracy", "validation_precision", "validation_recall",
                              "validation_f1", "validation_roc_auc"]
        test_columns = ["model", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
        validation_view = table[validation_columns].rename(
            columns=lambda c: c.removeprefix("validation_").replace("_", " ").title())
        test_view = table[test_columns].rename(
            columns=lambda c: c.removeprefix("test_").replace("_", " ").title())
        for view in (validation_view, test_view):
            for col in view.columns[1:]:
                view[col] = view[col].map(lambda x: f"{x:.3f}" if np.isfinite(x) else "—")
        st.markdown("**Validation · used for model selection**")
        st.dataframe(validation_view, hide_index=True, width="stretch")
        st.markdown("**Final test · holdout evaluation**")
        st.dataframe(test_view, hide_index=True, width="stretch")
        if np.isfinite(latest_probability):
            probability_col, explanation_col = st.columns([1, 2])
            probability_col.metric("Model estimate: next close up", percent(latest_probability),
                help="The validation-selected model was refit on labels whose outcomes are known through the latest close. This is an uncalibrated model output, not a guaranteed probability or a holdout metric.")
            explanation_col.info(f"Selected using validation F1: **{chosen}**. Holdout results did not choose the model.")
            explanation_col.caption("Current model score only · the next session has not happened yet.")
        else:
            st.info(f"Selected using validation F1: **{chosen}**. No current probability is available from the latest feature row.")
        baseline_f1 = float(report["test"]["Majority baseline"]["f1"])
        selected_f1 = float(report["test"][chosen]["f1"])
        if selected_f1 < baseline_f1:
            st.warning(f"On this held-out period, {chosen} scored below the simple majority baseline on F1 ({selected_f1:.3f} vs {baseline_f1:.3f}).")
        else:
            st.info(f"On this held-out period, {chosen} scored at or above the majority baseline on F1 ({selected_f1:.3f} vs {baseline_f1:.3f}). This is one historical test sample, not evidence of future results.")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Walk-forward validation")
            if not wf.empty:
                st.dataframe(wf.style.format({c: "{:.3f}" for c in ("accuracy", "precision", "recall", "f1", "roc_auc")}),
                             hide_index=True, width="stretch")
            else:
                st.info("Not enough development observations for walk-forward folds.")
        with c2:
            st.subheader("Holdout confusion matrix")
            matrix = report["test"][chosen]["confusion_matrix"]
            cm = go.Figure(go.Heatmap(z=matrix, x=["Predicted down", "Predicted up"],
                y=["Actual down", "Actual up"], colorscale=[[0, "#142238"], [.5, "#187a74"], [1, "#72e0a3"]],
                text=matrix, texttemplate="%{text}", showscale=False))
            st.plotly_chart(style_plot(cm, 280), width="stretch", key="ml_confusion")
        st.subheader("Most influential features")
        selected = st.selectbox("Model", ["Logistic Regression", "Random Forest", "Gradient Boosting"],
                                index=["Logistic Regression", "Random Forest", "Gradient Boosting"].index(chosen))
        imp = feature_importance(fitted["models"][selected], list(features.columns)).head(12).sort_values("importance")
        fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[COLORS["teal"]])
        st.plotly_chart(style_plot(fig, 350), width="stretch", key="ml_importance")
        out = table.to_csv(index=False).encode()
        st.download_button("Download model comparison CSV", out, "quantscope_model_comparison.csv", "text/csv")
    except Exception as exc:
        st.error(f"Model evaluation could not complete: {exc}")


def render_backtest(market: MarketData | None = None) -> None:
    title("SIMULATION / STRATEGY TEST", "Strategy Backtesting", "Compare simple trading rules with buy-and-hold using explicit virtual execution costs.")
    if market is None:
        market, _, _ = render_market_context("strategy-backtesting")
    if market is None or market.frame.empty:
        st.info("Choose an instrument and load its history to test a strategy.")
        return
    bars = market.frame
    with st.form("backtest_controls"):
        if beginner_mode():
            st.caption("Start with two easy-to-compare rules. A backtest replays earlier data; it does not predict the next result.")
            strategies = ["Moving-average crossover", "Buy & hold"]
            capital = st.number_input("Starting virtual money", 1_000, 100_000_000, 100_000, step=10_000)
            fee_percent = st.number_input("Trading fees (% per side)", 0.0, 5.0, .10, step=.01,
                                          help="0.10% equals 10 basis points per side.")
            slip_percent = st.number_input("Estimated price difference (% per side)", 0.0, 5.0, .05, step=.01,
                                           help="0.05% equals 5 basis points per side.")
            costs, slippage = fee_percent * 100, slip_percent * 100
            max_dd, fast, slow = "Disabled", 20, 50
        else:
            first, second, third = st.columns(3)
            strategies = first.multiselect("Strategies", ["Moving-average crossover", "RSI mean reversion",
                "Momentum", "ML walk-forward", "Buy & hold"], default=["Moving-average crossover", "Buy & hold"])
            capital = second.number_input("Initial virtual capital (₹)", 1_000, 100_000_000, 100_000, step=10_000)
            costs = third.number_input("Transaction cost (bps / side)", 0.0, 500.0, 10.0, step=1.0)
            slippage = first.number_input("Slippage (bps / side)", 0.0, 500.0, 5.0, step=1.0)
            max_dd = second.selectbox("Drawdown stop", ["Disabled", "10%", "15%", "20%", "25%"], index=0)
            short, long = third.columns(2)
            fast = short.number_input("Fast moving-average sessions", 2, 100, 20)
            slow = long.number_input("Slow moving-average sessions", 3, 250, 50)
        run = st.form_submit_button("Run virtual backtest", type="primary", width="stretch")
    if not run:
        st.caption("Signals are formed at close and executed at the next available open. Cost and slippage are charged on exposure changes.")
        return
    if fast >= slow:
        st.error("Fast MA must be shorter than slow MA.")
        return
    signal_builders = {
        "Moving-average crossover": lambda: moving_average_crossover(bars, int(fast), int(slow)),
        "RSI mean reversion": lambda: rsi_mean_reversion(bars),
        "Momentum": lambda: momentum_strategy(bars),
        "ML walk-forward": lambda: walk_forward_ml_signal(bars),
        "Buy & hold": lambda: buy_and_hold(bars),
    }
    stop = None if max_dd == "Disabled" else float(max_dd.strip("%")) / 100
    results = {}
    try:
        with st.spinner("Simulating signal execution and transaction costs…"):
            for name in strategies:
                signal = signal_builders[name]()
                results[name] = run_backtest(bars, signal, initial_capital=float(capital),
                    transaction_cost_bps=float(costs), slippage_bps=float(slippage), max_drawdown_stop=stop)
            benchmark = run_backtest(bars, buy_and_hold(bars), initial_capital=float(capital),
                                     transaction_cost_bps=float(costs), slippage_bps=float(slippage))
        if not results:
            st.info("Select at least one strategy.")
            return
        st.subheader("After-cost strategy results")
        rows = []
        equity_fig = go.Figure()
        for name, result in results.items():
            m = result.metrics
            rows.append({"Strategy": name, "Final equity": m["final_equity"], "P&L": m["profit_loss"],
                         "CAGR": m["cagr"], "Volatility": m["annualized_volatility"], "Sharpe": m["sharpe"],
                         "Max drawdown": m["max_drawdown"], "Win rate": m["win_rate"], "Trades": m["trade_count"],
                         "Gross final equity": result.gross_metrics["final_equity"]})
            equity_fig.add_trace(go.Scatter(x=result.equity.index, y=result.equity.equity,
                name=name, line=dict(width=2)))
        equity_fig.add_trace(go.Scatter(x=benchmark.equity.index, y=benchmark.equity.equity,
            name="Buy & hold benchmark", line=dict(color=COLORS["muted"], dash="dash", width=1.5)))
        st.plotly_chart(style_plot(equity_fig, 390), width="stretch", key="backtest_equity")
        table = pd.DataFrame(rows)
        st.dataframe(table.style.format({"Final equity": format_inr, "P&L": format_inr,
            "CAGR": "{:.2%}", "Volatility": "{:.2%}", "Max drawdown": "{:.2%}",
            "Win rate": "{:.2%}", "Gross final equity": format_inr, "Sharpe": "{:.2f}"}),
            hide_index=True, width="stretch")
        selected_name = st.selectbox("Trade history", list(results))
        st.dataframe(results[selected_name].trades, hide_index=True, width="stretch", height=280)
        st.download_button("Download strategy metrics CSV", table.to_csv(index=False).encode(),
                           "quantscope_backtest_summary.csv", "text/csv")
        st.caption("Returns use open-to-open holding intervals after a close signal executes at the next open. This virtual simulation excludes taxes, market impact, liquidity constraints and corporate-action cash-flow timing beyond adjusted prices.")
    except Exception as exc:
        st.error(f"Backtest could not complete: {exc}")


def _portfolio_data(start: date, end: date, tickers: list[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    prices, errors = {}, {}
    for ticker in tickers:
        try:
            data = cached_market_data(ticker, start, end, 0)
            prices[ticker] = data.frame.Close.rename(ticker)
        except Exception as exc:
            errors[ticker] = str(exc)
    if len(prices) < 2:
        raise ValueError("At least two symbols need usable market data. " + "; ".join(f"{k}: {v}" for k, v in errors.items()))
    return pd.concat(prices.values(), axis=1).pct_change().dropna(how="any"), errors


def render_portfolio(start: date | None = None, end: date | None = None) -> None:
    title("PORTFOLIO / ALLOCATION", "Portfolio Optimizer", "Compare historical portfolio allocations and see the trade-off between return and risk.")
    if start is None or end is None:
        start, end = render_period_context("portfolio-optimizer")
    options = list(EQUITY_TICKERS)
    selected = st.multiselect("Practice stocks" if PUBLIC_DEMO and beginner_mode() else "Assets",
                              options, default=options[:3], format_func=instrument_name)
    if len(selected) < 2:
        st.info("Select at least two stocks to calculate portfolio risk and efficient allocations.")
        return
    try:
        with st.spinner("Loading aligned history and calculating portfolio statistics…"):
            returns, errors = _portfolio_data(start, end, selected)
        if errors:
            st.warning("Some selected instruments were excluded: " + "; ".join(errors))
        if returns.shape[1] < 2:
            st.error("Fewer than two usable instruments remain.")
            return
        st.caption(f"{returns.shape[1]} assets · {len(returns):,} aligned return observations · Historical estimates only")
        if beginner_mode():
            mode = "Equal weight"
            st.caption("Beginner mode starts with an equal share of the virtual allocation for each selected stock.")
        else:
            mode = st.radio("Allocation", ["Equal weight", "Custom weights", "Minimum volatility",
                "Maximum historical Sharpe"], horizontal=True, key="portfolio_advanced_mode")
        if mode == "Equal weight":
            weights = np.repeat(1 / returns.shape[1], returns.shape[1])
        elif mode == "Custom weights":
            raw = []
            cols = st.columns(returns.shape[1])
            for i, ticker in enumerate(returns.columns):
                raw.append(cols[i].number_input(ticker, 0.0, 1.0, 1 / returns.shape[1], .01, key=f"weight_{ticker}"))
            if sum(raw) <= 0:
                st.error("At least one weight must be positive.")
                return
            weights = np.array(raw) / sum(raw)
            st.caption("Weights are normalized to sum to 100%.")
        else:
            weights = optimize_portfolio(returns, "min_volatility" if mode == "Minimum volatility" else "max_sharpe")
        summary = portfolio_summary(returns, weights)
        p_returns = portfolio_returns(returns, weights)
        stats = performance_metrics(p_returns)
        metric_grid([
            ("Historical annual return", percent(summary["annualized_return"]), None,
             "A compounded annualized rate measured over this selected history."),
            ("Annualized volatility", percent(summary["annualized_volatility"]), None,
             "The portfolio's historical return variation, scaled to one year."),
            ("Historical Sharpe ratio", number(summary["sharpe"]), None,
             "Historical excess return relative to measured volatility."),
            ("Largest decline from a peak", percent(float(stats["max_drawdown"])), None,
             "The largest drop from an earlier portfolio peak in the selected sample."),
        ])
        st.caption(f"{len(returns):,} aligned daily return observations · estimated from this period only")
        st.subheader("Diversification analysis")
        metric_grid([
            ("Diversification ratio", number(summary["diversification_ratio"]), None,
             "Weighted average asset volatility divided by portfolio volatility; higher means more historical volatility reduction."),
            ("Effective number of holdings", number(summary["effective_assets"]), None,
             "Inverse Herfindahl concentration, 1 / sum(weight²). Equal weights give the selected asset count."),
        ])
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Selected allocation")
            allocation = pd.DataFrame({"Instrument": [instrument_name(ticker) for ticker in returns.columns], "Weight": weights})
            f = px.pie(allocation, values="Weight", names="Instrument", hole=.62,
                       color_discrete_sequence=[COLORS["teal"], COLORS["blue"], COLORS["green"], COLORS["amber"], "#b08aff", "#ff8a6f"])
            st.plotly_chart(style_plot(f, 340), width="stretch", key="allocation_pie")
            st.dataframe(allocation.style.format({"Weight": "{:.2%}"}), hide_index=True, width="stretch")
        with right:
            st.subheader("Historical return correlation")
            corr = returns.corr()
            f = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                colorscale=[[0, "#4269a9"], [.5, "#101a29"], [1, "#28a88f"]], text=corr.round(2).values,
                texttemplate="%{text:.2f}", colorbar=dict(title="ρ")))
            st.plotly_chart(style_plot(f, 340), width="stretch", key="portfolio_corr")
        st.subheader("Efficient frontier and Monte Carlo allocations")
        sim = monte_carlo_portfolios(returns, 2500)
        efficient = efficient_frontier(returns, 35)
        frontier = px.scatter(sim, x="annualized_volatility", y="annualized_return", color="sharpe",
            color_continuous_scale=[[0, "#275d6b"], [.5, "#48d7c1"], [1, "#f2c46d"]], opacity=.65,
            labels={"annualized_volatility": "Annualized volatility", "annualized_return": "Annualized historical return"})
        frontier.add_trace(go.Scatter(x=efficient.annualized_volatility, y=efficient.annualized_return,
                name="Minimum-risk frontier", mode="lines", line=dict(color="#f1f5f9", width=2)))
        frontier.add_trace(go.Scatter(x=[summary["annualized_volatility"]], y=[summary["annualized_return"]],
            name="Selected", mode="markers", marker=dict(size=13, color="#ffffff", symbol="diamond")))
        frontier.update_xaxes(tickformat=".0%")
        frontier.update_yaxes(tickformat=".0%")
        st.plotly_chart(style_plot(frontier, 390), width="stretch", key="efficient_frontier")
        st.download_button("Download portfolio return series", p_returns.rename("Portfolio return").to_csv().encode(),
                           "quantscope_portfolio_returns.csv", "text/csv")
        st.caption("Monte Carlo points are random historical allocations, not future scenarios. Optimizer outputs depend strongly on sample period and expected returns; they are not investment recommendations.")
    except Exception as exc:
        st.error(f"Portfolio calculation could not complete: {exc}")


def render_risk(market: MarketData | None = None, start: date | None = None,
                end: date | None = None) -> None:
    benchmark_name = "synthetic market index" if PUBLIC_DEMO else "NIFTY 50 benchmark"
    title("PORTFOLIO / RISK", "Risk Analytics", f"Understand price variation, peak-to-trough declines, and the relationship to the {benchmark_name}.")
    if market is None:
        market, start, end = render_market_context("risk-analytics")
    if market is None or market.frame.empty:
        st.info("Choose an instrument and load its history to see the risk measures.")
        return
    start = start or market.frame.index[0].date()
    end = end or market.frame.index[-1].date()
    returns = daily_returns(market.frame.Close)
    stats = performance_metrics(returns)
    benchmark = None
    if market.ticker != BENCHMARK_TICKER:
        try:
            benchmark = cached_market_data(BENCHMARK_TICKER, start, end, 0)
        except Exception:
            pass
    beta_value = beta(returns, daily_returns(benchmark.frame.Close)) if benchmark is not None and not benchmark.frame.empty else float("nan")
    metric_grid([
        ("Annual volatility", percent(float(stats["annualized_volatility"])), None,
         "A measure of how widely daily returns varied, scaled to one year."),
        ("Maximum drawdown", percent(float(stats["max_drawdown"])), None,
         "The largest loss from a previous peak to a later trough in this sample."),
        ("95% historical VaR", percent(float(stats["historical_var"])), None,
         "The 5th-percentile daily loss cutoff in the selected historical sample; it is not a worst-case limit."),
        ("95% historical CVaR", percent(float(stats["historical_cvar"])), None,
         "Average loss among the sample observations at or beyond the historical VaR cutoff."),
        (("Beta vs generated index" if PUBLIC_DEMO else "Beta vs NIFTY 50"), number(beta_value), None,
         "Historical co-movement with the selected benchmark; it can change over time."),
    ])
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Daily return distribution")
        fig = px.histogram(returns * 100, nbins=50, labels={"value": "Daily return (%)"},
                           color_discrete_sequence=[COLORS["teal"]])
        fig.add_vline(x=-float(stats["historical_var"]) * 100, line_dash="dash", line_color=COLORS["red"],
                      annotation_text="95% VaR threshold")
        st.plotly_chart(style_plot(fig, 330), width="stretch", key="risk_distribution")
    with right:
        st.subheader("Drawdown path")
        wealth = (1 + returns).cumprod()
        dd = wealth / wealth.cummax() - 1
        fig = go.Figure(go.Scatter(x=dd.index, y=dd * 100, fill="tozeroy",
            line=dict(color=COLORS["red"], width=1.5), fillcolor="rgba(255,107,120,.12)", name="Drawdown"))
        fig.update_yaxes(title="From prior peak (%)")
        st.plotly_chart(style_plot(fig, 330), width="stretch", key="risk_drawdown")
    benchmark_note = ("The comparison index is synthetic and generated with the same seeded demo process."
                      if PUBLIC_DEMO else "Beta is sample covariance with NIFTY 50 divided by NIFTY 50 sample variance. `^NSEI` is a price index, not a total-return index.")
    with st.expander("What these risk measures mean" if beginner_mode() else "Method and assumptions"):
        st.markdown("If a virtual portfolio rises to ₹1,00,000 and later falls to ₹75,000, its drawdown from that peak is 25%. Historical VaR is a sample quantile, not a guarantee that losses stop at the displayed number. CVaR averages the observations beyond that cutoff. " + benchmark_note + " All measures are backward-looking and may miss regime changes or tail events.")


def render_reports() -> None:
    title("RESOURCES / RESEARCH METHOD", "Methodology", "Understand the assumptions behind QuantScope's market, model, replay, and risk calculations.")
    if beginner_mode():
        st.info("QuantScope uses historical examples to explain methods. A backtest, model score, or risk estimate cannot guarantee a future result.")
        with st.expander("Formulas and detailed assumptions"):
            _render_method_formulas()
    else:
        _render_method_formulas()


def _render_method_formulas() -> None:
    st.subheader("Return and risk conventions")
    formulas = [
        ("Simple daily return", "rₜ = Pₜ / Pₜ₋₁ − 1", "Adjusted closes; first observation omitted."),
        ("Cumulative return", "∏ₜ(1 + rₜ) − 1", "Geometric compounding."),
        ("CAGR", "(∏ₜ(1 + rₜ))^(252 / n) − 1", "252 sessions per year; undefined for nonpositive terminal wealth."),
        ("Annualized volatility", "sample σ(r) × √252", "Sample standard deviation of daily returns."),
        ("Sharpe", "mean(r − r_f) / sample σ(r − r_f) × √252", "Zero risk-free rate by default."),
        ("Sortino", "mean(r − r_f) / downside RMS × √252", "Downside RMS uses negative excess returns."),
        ("Maximum drawdown", "min(wealth / prior peak − 1)", "Initial wealth of 1 is the starting peak."),
        ("Historical VaR / CVaR", "−Q₀.₀₅(r); −mean(r | r ≤ Q₀.₀₅)", "Positive loss magnitudes at 95% confidence."),
        ("Beta", "cov(r_asset, r_market) / var(r_market)", "Sample estimates on aligned sessions."),
    ]
    for measure, formula, assumption in formulas:
        st.markdown(f"**{measure}** · `{formula}`  \n{assumption}")
    st.subheader("Data and model controls")
    source_note = ("- Public demo prices are deterministic generated weekdays. They are synthetic, contain no exchange holidays or corporate actions, and are not market evidence. No provider data is requested or stored."
                   if PUBLIC_DEMO else "- Yahoo Finance daily bars are requested using `auto_adjust=True`. The source is unofficial; review provider and exchange terms before redistribution.")
    benchmark_note = ("- The public demo benchmark is a seeded synthetic path, not the NIFTY 50 or any investable index."
                      if PUBLIC_DEMO else "- `^NSEI` is a price index, not a total-return index; comparisons against distribution-adjusted stocks are not perfectly apples-to-apples.")
    cache_note = ("- Public synthetic data is generated in memory. Uploaded CSVs and replay state are not written to shared storage."
                  if PUBLIC_DEMO else "- Missing price bars are dropped, duplicate dates keep the last row, and invalid OHLC bars are removed. The SQLite cache stores normalized bars locally for six hours by default. Data coverage is not guaranteed.")
    st.markdown(f"""
{source_note}
{benchmark_note}
{cache_note}
- Direction label at close *t*: 1 when adjusted close at *t+1* is greater than close at *t*. All features are trailing and causal; the label is shifted forward exactly one session.
- Train/validation/test split is chronological with one-row gaps to keep next-session labels from crossing split boundaries. Validation F1 selects the model. Final test results are reported separately and are not used for selection.
- Logistic regression standardization is inside an sklearn pipeline fit on training rows. Random Forest and Gradient Boosting use tree splits without scaling. A majority classifier is the baseline.
- Walk-forward folds expand the training window and evaluate later development blocks. Random shuffling is not used.
- Backtest signal is formed at the close and enters at the next session open. Holding returns are open-to-open. Transaction costs and slippage are charged on changes in signed exposure. Returns are virtual and omit taxes, borrow costs, market impact and liquidity constraints.
- Portfolio optimizers are long-only and fully invested. Historical means and covariance drive expected return and risk; small changes in sample period can materially change allocations.
""")
    st.subheader("Data exports")
    st.caption("Market, model, and strategy exports are available on their pages. Missing results remain unavailable instead of being filled with sample values.")
    st.warning("Educational research only. Nothing here is investment advice, a brokerage service, or an offer to trade.")


_NAV_DEFINITION = [
    ("Overview", [
        ("dashboard", "Dashboard", ":material/dashboard:"),
        ("market-overview", "Market Overview", ":material/monitoring:"),
        ("stock-explorer", "Stock Explorer", ":material/candlestick_chart:"),
    ]),
    ("AI Research", [
        ("machine-learning", "Machine Learning Lab", ":material/psychology:"),
        ("ai-explanations", "AI Explanations", ":material/insights:"),
        ("model-reliability", "Model Reliability", ":material/verified_user:"),
        ("news-sentiment", "News Sentiment", ":material/article:"),
    ]),
    ("Simulations", [
        ("time-machine", "Market Time Machine", ":material/history:"),
        ("human-vs-ai", "Human vs AI", ":material/compare_arrows:"),
        ("strategy-backtesting", "Strategy Backtesting", ":material/query_stats:"),
    ]),
    ("Portfolio & Risk", [
        ("portfolio-optimizer", "Portfolio Optimizer", ":material/pie_chart:"),
        ("risk-analytics", "Risk Analytics", ":material/shield:"),
        ("stress-simulator", "Stress Simulator", ":material/bolt:"),
    ]),
    ("Resources", [
        ("research-reports", "Research Reports", ":material/description:"),
        ("learn-finance", "Learn Finance", ":material/school:"),
        ("methodology", "Methodology", ":material/menu_book:"),
    ]),
]


def _route_renderer(page_key: str):
    def render() -> None:
        render_route(page_key)
    render.__name__ = f"render_{page_key.replace('-', '_')}"
    return render


def _build_navigation():
    groups: dict[str, list[st.Page]] = {}
    pages: dict[str, st.Page] = {}
    for group, definitions in _NAV_DEFINITION:
        groups[group] = []
        for page_key, label, icon in definitions:
            page = st.Page(_route_renderer(page_key), title=label, icon=icon,
                           url_path=page_key, default=(page_key == "dashboard"))
            groups[group].append(page)
            pages[page_key] = page
    return groups, pages


PAGE_GROUPS, PAGE_BY_KEY = _build_navigation()


def _public_notice() -> None:
    if not PUBLIC_DEMO:
        st.caption("Local research mode · use permitted historical data or files you have rights to process.")
        return
    st.info("Practice mode · Simulated prices and virtual money. No real trades are placed.",
            icon=":material/science:")
    with st.expander("About practice mode · generated prices, privacy, and research limits"):
        st.markdown("""
- Prices and the benchmark path are deterministic generated examples; they are not exchange prices or investment research.
- Replay state and uploaded CSV content stay in temporary app memory under a random session link and survive refresh while the worker stays running. Sessions expire after six inactive hours or a worker restart. Do not share the link or upload sensitive data.
- No headlines are bundled, and no market-data provider is contacted.
- Local mode also supports historical market research using permitted provider data or user-supplied files.
- QuantScope is educational software, not investment advice or a trading service.
""")


def _render_dashboard_snapshot() -> None:
    engine = st.session_state.get("replay_engine")
    if engine is None:
        metric_grid([
            ("Virtual portfolio value", "—", None, "Start a simulation to see your current virtual account value."),
            ("Profit or loss", "—", None, "No simulation has run in this browser session."),
            ("Portfolio return", "—", None, "The dashboard does not invent a portfolio result."),
            ("Largest decline", "—", None, "Risk measures appear after you start and advance a simulation."),
        ])
        st.caption("Benchmark comparison is available inside a simulation. Nothing here is a real account balance.")
        return
    summary = engine.summary()
    human_rows = summary.loc[summary["Competitor"].eq("Human")]
    if human_rows.empty:
        st.info("This simulation does not contain a human portfolio summary yet.")
        return
    human = human_rows.iloc[0]
    pnl = float(human["Portfolio value"]) - float(engine.config.initial_capital)
    metric_grid([
        ("Virtual portfolio value", money(float(human["Portfolio value"])), None,
         "Current cash plus the marked value of virtual holdings in this session."),
        ("Profit or loss", money(pnl), None,
         "Current virtual value minus starting virtual capital; includes open holdings."),
        ("Portfolio return", percent(float(human["Total return"])), None,
         "Return for this simulation from its start through the current session."),
        ("Largest decline", percent(float(human["Max drawdown"])), None,
         "Largest peak-to-trough decline recorded so far in this virtual portfolio."),
    ])
    benchmark = summary.loc[summary["Competitor"].str.contains("benchmark|index", case=False, regex=True)]
    if benchmark.empty:
        st.caption("No benchmark was added to this simulation.")
    else:
        st.caption(f"Benchmark comparison · {benchmark.iloc[0]['Competitor']}: {percent(float(benchmark.iloc[0]['Total return']))} through {engine.current_date:%d %b %Y}")


def _render_dashboard_chart() -> None:
    engine = st.session_state.get("replay_engine")
    if engine is not None:
        curves = engine.equity_frame()
        if curves.empty:
            st.info("Advance this simulation to build a portfolio performance chart.")
            return
        fig = px.line(curves, x="date", y="equity", color="Competitor",
                      labels={"date": "Session", "equity": "Virtual value (₹)"})
        fig.update_yaxes(tickprefix="₹", tickformat="~s")
        fig = adaptive_date_axis(style_plot(fig, 320), curves["date"])
        st.plotly_chart(fig, width="stretch", key="dashboard_simulation_chart")
        return
    if PUBLIC_DEMO:
        begin, finish = default_history()
        data = cached_market_data(BENCHMARK_TICKER, begin, finish, False)
        fig = go.Figure(go.Scatter(x=data.frame.index, y=data.frame.Close, mode="lines",
            name="Generated index example", line=dict(color=COLORS["teal"], width=2),
            fill="tozeroy", fillcolor="rgba(45,212,191,.09)"))
        fig.update_yaxes(title="Generated index level")
        st.plotly_chart(style_plot(fig, 300), width="stretch", key="dashboard_demo_chart")
        st.caption("Generated market example only · not portfolio performance, market history, or a forecast.")
    else:
        st.info("Your portfolio chart appears after you start a simulation. Choose a market page to load permitted historical data.")


def _render_feature_card(page_key: str, heading: str, copy: str) -> None:
    with st.container(border=True):
        st.subheader(heading)
        st.markdown(f'<div class="qs-feature-copy">{copy}</div>', unsafe_allow_html=True)
        st.page_link(PAGE_BY_KEY[page_key], label=f"Open {heading}", width="stretch")


def render_dashboard() -> None:
    st.markdown('<div class="qs-hero"><div class="qs-kicker">QUANTSCOPE / RESEARCH WORKSPACE</div><h1>Explore markets. Test strategies. Understand AI.</h1><p>Practice investing with virtual money, compare decisions with automated strategies, and learn how financial risk works.</p></div>', unsafe_allow_html=True)
    action_left, action_right = st.columns(2)
    if action_left.button("Start a simulation", type="primary", width="stretch", key="dashboard_start_simulation"):
        st.switch_page(PAGE_BY_KEY["time-machine"])
    action_right.page_link(PAGE_BY_KEY["machine-learning"], label="Explore AI models", width="stretch")
    action_left.page_link(PAGE_BY_KEY["risk-analytics"], label="Analyze portfolio risk", width="stretch")
    if action_right.button("Take a guided tour", width="stretch", key="dashboard_start_tour"):
        st.session_state["qs_tour_step"] = 0
        st.session_state["qs_tour_dismissed"] = False
        st.rerun()

    _render_dashboard_snapshot()
    st.subheader("Generated market example" if PUBLIC_DEMO and st.session_state.get("replay_engine") is None
                 else "Portfolio path")
    _render_dashboard_chart()
    render_guided_tour(PAGE_BY_KEY)

    st.subheader("Explore QuantScope")
    first_row = st.columns(2)
    second_row = st.columns(2)
    with first_row[0]:
        _render_feature_card("time-machine", "Market Time Machine", "Travel through historical or simulated markets and schedule virtual trades.")
    with first_row[1]:
        _render_feature_card("human-vs-ai", "Human vs AI", "Compare your session with automated strategies on the same virtual dates.")
    with second_row[0]:
        _render_feature_card("machine-learning", "AI Intelligence", "Inspect chronological model tests, baselines, and limitations.")
    with second_row[1]:
        _render_feature_card("stress-simulator", "Risk Simulator", "Explore how portfolio paths respond to stated stress assumptions.")

    engine = st.session_state.get("replay_engine")
    st.subheader("Recent simulation activity")
    if engine is None or not engine.trades:
        st.info("No simulation activity yet. Start a simulation to create your own virtual trade history.")
    else:
        recent = pd.DataFrame(engine.trades[-5:]).iloc[::-1]
        st.dataframe(recent, hide_index=True, width="stretch")


def render_route(page_key: str) -> None:
    if page_key == "dashboard":
        render_dashboard()
    elif page_key == "market-overview":
        render_overview()
    elif page_key == "stock-explorer":
        render_stock()
    elif page_key == "machine-learning":
        render_ml()
    elif page_key == "ai-explanations":
        render_explainability(None)
    elif page_key == "model-reliability":
        render_reliability(None)
    elif page_key == "news-sentiment":
        render_news(None, None)
    elif page_key == "time-machine":
        render_time_machine(*default_history())
    elif page_key == "human-vs-ai":
        render_human_vs_ai()
    elif page_key == "strategy-backtesting":
        render_backtest()
    elif page_key == "portfolio-optimizer":
        render_portfolio()
    elif page_key == "risk-analytics":
        render_risk()
    elif page_key == "stress-simulator":
        render_stress(None, None)
    elif page_key == "research-reports":
        render_research_reports(None, None, None)
    elif page_key == "learn-finance":
        render_glossary(PAGE_BY_KEY)
    elif page_key == "methodology":
        render_reports()
    else:
        st.error("This workspace is unavailable.")


def main() -> None:
    page = st.navigation(PAGE_GROUPS, position="hidden")
    st.html(APP_CSS)
    if PUBLIC_DEMO:
        session_token = ensure_public_session_token()
        if st.session_state.get("_qs_public_session_token") != session_token:
            st.session_state["replay_engine"] = load_public_replay(session_token)
            st.session_state["_qs_public_session_token"] = session_token
    st.session_state.setdefault("qs_experience_mode", "Beginner")
    selected_group = next(group for group, pages in PAGE_GROUPS.items() if page in pages)
    with st.sidebar:
        st.markdown("## QuantScope")
        st.caption("SYNTHETIC PRACTICE" if PUBLIC_DEMO else "LOCAL RESEARCH")
        st.radio("Experience mode", ["Beginner", "Advanced"], horizontal=True,
                 key="qs_experience_mode", help="Changes explanations and visible controls. Calculations stay the same.")
        st.caption(f"Selected · {page.title}")
        for group, pages in PAGE_GROUPS.items():
            with st.expander(group, expanded=(group == selected_group)):
                for destination in pages:
                    st.page_link(destination, label=destination.title, icon=destination.icon, width="stretch")
    _public_notice()
    page.run()
    st.divider()
    st.caption("QuantScope · Educational financial research · Historical and generated data cannot guarantee future outcomes.")


if __name__ == "__main__":
    main()
