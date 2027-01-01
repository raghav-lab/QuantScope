"""QuantScope interactive Streamlit application."""

from __future__ import annotations

import logging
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
from quantscope.config import (BENCHMARK_TICKER, DEFAULT_TICKERS, EQUITY_TICKERS,
                               MIN_DATA_DATE, PUBLIC_DEMO)
from quantscope.data.market_data import MarketData, get_active_market_data, import_csv_data
from quantscope.dashboard.components import (COLORS, PLOT_LAYOUT, money, number, percent,
                                            style_plot, title)
from quantscope.dashboard.research_pages import (render_explainability, render_human_vs_ai,
    render_news, render_reliability, render_research_reports, render_stress, render_time_machine)
from quantscope.ml.pipeline import (evaluate_models, feature_importance, make_dataset,
                                    latest_direction_probability, walk_forward_validation)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
st.set_page_config(page_title="QuantScope | Market Intelligence", page_icon=None,
                   layout="wide", initial_sidebar_state="auto")

st.markdown("""
<style>
.stApp { background: radial-gradient(ellipse at 78% -16%, #182c3e 0, #0a111d 45%); }
html, body, [class*="css"] { font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
h1,h2,h3 { font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; letter-spacing: -.035em; }
.block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1480px; }
[data-testid="stSidebar"] { background: #0c1522; border-right: 1px solid rgba(145,160,180,.12); }
[data-testid="stMetric"] { background: linear-gradient(145deg, rgba(21,36,53,.9), rgba(14,25,39,.75)); padding: 15px 18px; border: 1px solid rgba(145,160,180,.14); border-radius: 13px; }
[data-testid="stMetricLabel"] { color: #91a0b4; }
[data-testid="stMetricValue"] { color: #e9f2fb; }
.qs-kicker { text-transform: uppercase; color: #48d7c1; font-size: .73rem; font-weight: 700; letter-spacing: .14em; }
.qs-subtitle { color: #9cabbc; margin-top: -.55rem; margin-bottom: 1.25rem; }
.qs-card { background: rgba(17,28,43,.78); border: 1px solid rgba(145,160,180,.13); border-radius: 14px; padding: 1rem 1.2rem; }
div[data-testid="stCaptionContainer"] { color: #91a0b4; }
div.stButton > button[kind="primary"] { background: #2a877e; border: 1px solid #48d7c1; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=900, show_spinner=False)
def cached_market_data(ticker: str, start: date, end: date, refresh: int) -> MarketData:
    """Cache either public synthetic bars or the local provider-backed source."""
    return get_active_market_data(ticker, start, end, force_refresh=bool(refresh))


def sidebar() -> tuple[str, date, date, MarketData | None]:
    with st.sidebar:
        st.markdown("## Quant<span style='color:#48d7c1'>Scope</span>", unsafe_allow_html=True)
        st.caption("SYNTHETIC PUBLIC DEMO" if PUBLIC_DEMO else "MARKET INTELLIGENCE · INDIA")
        st.divider()
        pages = ["OVERVIEW · Market Overview", "OVERVIEW · Stock Analysis",
            "RESEARCH · Machine Learning Lab", "RESEARCH · Financial News Intelligence",
            "RESEARCH · Explainable AI", "RESEARCH · Model Reliability",
            "SIMULATION · Market Time Machine", "SIMULATION · Strategy Backtesting",
            "SIMULATION · Human vs AI", "SIMULATION · Black Swan Simulator",
            "PORTFOLIO · Portfolio Optimizer", "PORTFOLIO · Risk Analytics",
            "REPORTS · Research Reports", "REPORTS · Reports & Methodology"]
        selected_page = st.selectbox("Workspace", pages, index=6, label_visibility="collapsed", key="navigation")
        page = selected_page.split(" · ", maxsplit=1)[1]
        st.divider()
        today = date.today()
        start_default = today - timedelta(days=365 * 3)
        date_range = st.date_input("History window", (start_default, today - timedelta(days=1)),
                                   min_value=date.fromisoformat(MIN_DATA_DATE), max_value=today,
                                   help=("Synthetic weekdays only; dates are a reproducible demo clock." if PUBLIC_DEMO
                                         else "End date is inclusive. Yahoo Finance may not provide every session."))
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start, end = date_range
        else:
            start, end = start_default, today - timedelta(days=1)
        no_sidebar_market = {"Market Time Machine", "Human vs AI", "Financial News Intelligence",
                             "Black Swan Simulator", "Portfolio Optimizer", "Reports & Methodology"}
        if page in no_sidebar_market:
            st.caption("Use the page controls to select instruments and assumptions.")
        else:
            st.markdown("**Synthetic demo data**" if PUBLIC_DEMO else "**Market data**")
            labels = list(DEFAULT_TICKERS)
            label = st.selectbox("Instrument", labels, index=0)
            custom = "" if PUBLIC_DEMO else st.text_input("Or enter Yahoo Finance ticker", placeholder="e.g. LT.NS")
            ticker = custom.strip().upper() or DEFAULT_TICKERS[label]
            refresh = False if PUBLIC_DEMO else st.button("Refresh provider data", width="stretch")
            uploaded = st.file_uploader("Import OHLCV CSV", type=["csv"], help="Expected Date, Open, High, Low, Close, Volume. Include Adj Close to adjust OHLC; without it, prices are assumed already adjusted.")
            if uploaded is not None:
                try:
                    market = import_csv_data(uploaded.getvalue(), custom.strip().upper() or None)
                    market = MarketData(market.ticker, market.frame.loc[(market.frame.index.date >= start) &
                                       (market.frame.index.date <= end)], market.source, None, False)
                    st.success(f"Loaded {len(market.frame):,} CSV rows")
                    return page, start, end, market
                except Exception as exc:
                    st.error(str(exc))
            st.caption("Seeded synthetic bars · no market provider calls" if PUBLIC_DEMO
                       else "Free public data source · adjusted daily bars")
    if end <= start:
        st.error("Choose a start date before the end date.")
        return page, start, end, None
    if page in {"Portfolio Optimizer", "Reports & Methodology",
                "Financial News Intelligence", "Market Time Machine", "Human vs AI",
                "Black Swan Simulator"}:
        return page, start, end, None
    try:
        market = cached_market_data(ticker, start, end, int(refresh))
        st.sidebar.caption(f"{market.source} · {len(market.frame):,} sessions" +
                           (" · stale" if market.stale else " · current"))
        return page, start, end, market
    except Exception as exc:
        st.sidebar.error(f"Market data unavailable: {exc}")
        return page, start, end, None


def render_overview(market: MarketData | None) -> None:
    title("MARKETS / SNAPSHOT", "Market overview", "A clear view of price, trend and realized risk from the selected historical window.")
    if market is None or market.frame.empty:
        st.info("Market bars are unavailable for this selection. Try a different ticker or import an OHLCV CSV.")
        return
    bars = market.frame
    close = bars["Close"]
    returns = daily_returns(close)
    stats = performance_metrics(returns)
    delta = close.iloc[-1] / close.iloc[-2] - 1 if len(close) > 1 else float("nan")
    columns = st.columns(5)
    columns[0].metric("Latest adjusted close", money(float(close.iloc[-1])), percent(delta) + " 1D" if np.isfinite(delta) else None)
    columns[1].metric("Window return", percent(float(stats["total_return"])))
    columns[2].metric("Annualized volatility", percent(float(stats["annualized_volatility"])))
    columns[3].metric("Max drawdown", percent(float(stats["max_drawdown"])))
    columns[4].metric("Sessions", f"{len(bars):,}")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.76, .24], vertical_spacing=.035)
    fig.add_trace(go.Candlestick(x=bars.index, open=bars.Open, high=bars.High, low=bars.Low, close=bars.Close,
        name=market.ticker, increasing_line_color=COLORS["green"], decreasing_line_color=COLORS["red"],
        increasing_fillcolor=COLORS["green"], decreasing_fillcolor=COLORS["red"]), row=1, col=1)
    for window, color in ((20, COLORS["teal"]), (50, COLORS["blue"])):
        fig.add_trace(go.Scatter(x=bars.index, y=close.rolling(window).mean(), name=f"MA {window}",
                                 line=dict(color=color, width=1.5)), row=1, col=1)
    fig.add_trace(go.Bar(x=bars.index, y=bars.Volume, name="Volume", marker_color="rgba(115,152,255,.45)"), row=2, col=1)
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
        st.dataframe(bars.tail(8).iloc[::-1].style.format({c: "{:,.2f}" for c in bars.columns}),
                     width="stretch", height=270)
    st.caption(f"Source: {market.source} · Last bar: {bars.index[-1].date()} · Adjusted prices are used where supplied by the source.")


def render_stock(market: MarketData | None) -> None:
    title("SECURITY / DEEP DIVE", "Stock analysis", "Technical context and return statistics derived from adjusted historical prices.")
    if market is None or market.frame.empty:
        st.info("Load market bars or import a CSV to inspect a security.")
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
    metric_values = [("CAGR", percent(float(stats["cagr"]))),
                     ("Annual vol", percent(float(stats["annualized_volatility"]))),
                     ("Sharpe", number(float(stats["sharpe"]))),
                     ("Sortino", number(float(stats["sortino"]))),
                     ("Historical beta", number(b)),
                     ("95% daily CVaR", percent(float(stats["historical_cvar"])))]
    for start_index in (0, 3):
        row = st.columns(3)
        for column, (label, value) in zip(row, metric_values[start_index:start_index + 3]):
            column.metric(label, value)
    top, bottom = st.columns([1.6, 1])
    with top:
        st.subheader("Trend and volatility")
        features = technical_features(bars)
        f = go.Figure()
        f.add_trace(go.Scatter(x=bars.index, y=close, name="Adjusted close", line=dict(color=COLORS["teal"], width=2)))
        for window, color in ((20, COLORS["blue"]), (50, COLORS["amber"])):
            f.add_trace(go.Scatter(x=bars.index, y=close.rolling(window).mean(), name=f"MA {window}",
                                   line=dict(color=color, width=1.2)))
        f.update_yaxes(title="Price (₹)")
        st.plotly_chart(style_plot(f, 330), width="stretch", key="stock_price")
        vol = go.Figure(go.Scatter(x=features.index, y=features.volatility_20d * 100, name="20D volatility",
                                   line=dict(color=COLORS["amber"], width=1.5), fill="tozeroy"))
        vol.update_yaxes(title="Annualized (%)")
        st.plotly_chart(style_plot(vol, 220), width="stretch", key="stock_volatility")
    with bottom:
        st.subheader("Momentum indicators")
        rf = go.Figure(go.Scatter(x=bars.index, y=rsi(close), name="RSI 14", line=dict(color=COLORS["teal"], width=1.7)))
        rf.add_hline(y=70, line_dash="dot", line_color=COLORS["red"])
        rf.add_hline(y=30, line_dash="dot", line_color=COLORS["green"])
        rf.update_yaxes(range=[0, 100], title="RSI")
        st.plotly_chart(style_plot(rf, 260), width="stretch", key="stock_rsi")
        metric_rows = [{"Statistic": k.replace("_", " ").title(), "Value": v} for k, v in stats.items()]
        st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch", height=335)
    csv = bars.reset_index().to_csv(index=False).encode()
    st.download_button("Download adjusted OHLCV CSV", csv, f"{market.ticker.lower()}_ohlcv.csv", "text/csv")


def render_ml(market: MarketData | None) -> None:
    title("RESEARCH / CLASSIFICATION", "Machine learning lab", "Estimate next-session direction probabilities and inspect strictly chronological out-of-sample results.")
    if market is None or market.frame.empty:
        st.info("Load at least a few years of data for the purged chronological model comparison.")
        return
    bars = market.frame
    if len(bars) < 400:
        st.warning("Model comparisons need more history. Choose a longer date range (around two years or more).")
        return
    st.caption("Target: next session adjusted close above today's adjusted close. Features use data known at today's close. The final 20% is held out; validation selects the model, and the test block is evaluated once.")
    try:
        with st.spinner("Engineering causal features and evaluating chronological splits…"):
            features, target = make_dataset(bars)
            table, report, fitted = evaluate_models(features, target)
            wf = walk_forward_validation(features, target, model_name=report["selected_model_by_validation_f1"])
            chosen = report["selected_model_by_validation_f1"]
            latest_probability = latest_direction_probability(bars, chosen)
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
            probability_col.metric("Next-session up probability", percent(latest_probability),
                help="The selected model is refit on labels known through the latest close. This is not a holdout metric.")
            explanation_col.info(f"Selected using validation F1: **{chosen}**. Holdout results did not choose the model.")
            explanation_col.caption("Current estimate only; the next-session outcome is not yet observed.")
        else:
            st.info(f"Selected using validation F1: **{chosen}**. No current probability is available from the latest feature row.")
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


def render_backtest(market: MarketData | None) -> None:
    title("RESEARCH / VIRTUAL EXECUTION", "Strategy backtesting", "Compare rules-based signals with a passive benchmark under explicit next-open costs.")
    if market is None or market.frame.empty:
        st.info("Load market bars to run a historical virtual backtest.")
        return
    bars = market.frame
    with st.form("backtest_controls"):
        first, second, third = st.columns(3)
        strategies = first.multiselect("Strategies", ["Moving-average crossover", "RSI mean reversion",
            "Momentum", "ML walk-forward", "Buy & hold"], default=["Moving-average crossover", "Buy & hold"])
        capital = second.number_input("Initial virtual capital (₹)", 1_000, 100_000_000, 100_000, step=10_000)
        costs = third.number_input("Transaction cost (bps / side)", 0.0, 500.0, 10.0, step=1.0)
        slippage = first.number_input("Slippage (bps / side)", 0.0, 500.0, 5.0, step=1.0)
        max_dd = second.selectbox("Drawdown stop", ["Disabled", "10%", "15%", "20%", "25%"], index=0)
        short, long = third.columns(2)
        fast = short.number_input("Fast MA", 2, 100, 20)
        slow = long.number_input("Slow MA", 3, 250, 50)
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
        st.dataframe(table.style.format({"Final equity": "₹{:,.0f}", "P&L": "₹{:,.0f}",
            "CAGR": "{:.2%}", "Volatility": "{:.2%}", "Max drawdown": "{:.2%}",
            "Win rate": "{:.2%}", "Gross final equity": "₹{:,.0f}", "Sharpe": "{:.2f}"}),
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


def render_portfolio(start: date, end: date) -> None:
    title("PORTFOLIO / ALLOCATION", "Portfolio optimizer", "Explore long-only historical allocations, risk trade-offs and diversification across Indian equities.")
    options = list(EQUITY_TICKERS)
    selected = st.multiselect("Assets", options, default=options[:3])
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
        mode = st.radio("Allocation", ["Equal weight", "Custom weights", "Minimum volatility", "Maximum historical Sharpe"], horizontal=True)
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
        cards = st.columns(5)
        cards[0].metric("Historical annual return", percent(summary["annualized_return"]))
        cards[1].metric("Annualized volatility", percent(summary["annualized_volatility"]))
        cards[2].metric("Historical Sharpe", number(summary["sharpe"]))
        cards[3].metric("Max drawdown", percent(float(stats["max_drawdown"])))
        cards[4].metric("Observations", f"{len(returns):,}")
        st.subheader("Diversification analysis")
        d1, d2 = st.columns(2)
        d1.metric("Diversification ratio", number(summary["diversification_ratio"]),
                  help="Weighted average asset volatility divided by portfolio volatility; higher means more historical volatility reduction.")
        d2.metric("Effective number of holdings", number(summary["effective_assets"]),
                  help="Inverse Herfindahl concentration, 1 / sum(weight²). Equal weights give the selected asset count.")
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Selected allocation")
            allocation = pd.DataFrame({"Ticker": returns.columns, "Weight": weights})
            f = px.pie(allocation, values="Weight", names="Ticker", hole=.62,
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
            name="Minimum-risk frontier", mode="lines", line=dict(color="#ffffff", width=2.5)))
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


def render_risk(market: MarketData | None, start: date, end: date) -> None:
    benchmark_name = "synthetic market index" if PUBLIC_DEMO else "NIFTY 50 benchmark"
    title("RISK / DISTRIBUTION", "Risk analytics", f"Return distribution, tail risk and co-movement with the {benchmark_name}.")
    if market is None or market.frame.empty:
        st.info("Load market bars to calculate risk statistics.")
        return
    returns = daily_returns(market.frame.Close)
    stats = performance_metrics(returns)
    benchmark = None
    if market.ticker != BENCHMARK_TICKER:
        try:
            benchmark = cached_market_data(BENCHMARK_TICKER, start, end, 0)
        except Exception:
            pass
    beta_value = beta(returns, daily_returns(benchmark.frame.Close)) if benchmark is not None and not benchmark.frame.empty else float("nan")
    columns = st.columns(5)
    columns[0].metric("Annual volatility", percent(float(stats["annualized_volatility"])))
    columns[1].metric("Maximum drawdown", percent(float(stats["max_drawdown"])))
    columns[2].metric("95% historical VaR", percent(float(stats["historical_var"])))
    columns[3].metric("95% historical CVaR", percent(float(stats["historical_cvar"])))
    columns[4].metric("Beta vs synthetic index" if PUBLIC_DEMO else "Beta vs NIFTY 50", number(beta_value))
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
    st.subheader("Metric definitions")
    benchmark_note = ("The comparison index is synthetic and generated with the same seeded demo process."
                      if PUBLIC_DEMO else "Beta is sample covariance with NIFTY 50 divided by NIFTY 50 sample variance. `^NSEI` is a price index, not a total-return index.")
    st.markdown("**Historical VaR (95%)** is the 5th percentile loss cutoff of observed daily returns. **CVaR** is the mean loss among observations at or beyond that cutoff. " + benchmark_note + " These backward-looking estimates can miss regime changes and tail events.")


def render_reports() -> None:
    title("REFERENCE / AUDIT TRAIL", "Reports & methodology", "Definitions, assumptions and reproducibility notes for the analytics in QuantScope.")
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
    st.caption("Market, model and strategy CSV exports are available on their respective pages. QuantScope does not ship price history or report fitted results without running on an identified data window.")
    st.warning("Educational research only. Historical results and model probabilities do not guarantee future performance. Nothing here is investment advice or an offer to trade.")


def main() -> None:
    if PUBLIC_DEMO:
        st.info("**Public synthetic demo** · Instrument prices and benchmark paths are deterministic generated data, not real market data or research evidence. No live provider is queried. Uploaded files and replay state stay in this browser session and are not saved to a shared database.")
        with st.expander("Quick start · 30 seconds"):
            st.markdown("1. Pick one of the 14 workspaces in the sidebar.\n2. Explore seeded demo prices in Overview, Research, Portfolio, and Stress.\n3. In Market Time Machine, create a replay and place a virtual order; reset the browser session to clear it.\n4. News analysis has no bundled headlines. Upload a CSV only when you have rights to use its contents.")
    page, start, end, market = sidebar()
    if page == "Market Overview":
        render_overview(market)
    elif page == "Stock Analysis":
        render_stock(market)
    elif page == "Machine Learning Lab":
        render_ml(market)
    elif page == "Strategy Backtesting":
        render_backtest(market)
    elif page == "Portfolio Optimizer":
        render_portfolio(start, end)
    elif page == "Risk Analytics":
        render_risk(market, start, end)
    elif page == "Reports & Methodology":
        render_reports()
    elif page == "Market Time Machine":
        render_time_machine(start, end)
    elif page == "Human vs AI":
        render_human_vs_ai()
    elif page == "Model Reliability":
        render_reliability(market)
    elif page == "Explainable AI":
        render_explainability(market)
    elif page == "Black Swan Simulator":
        render_stress(start, end)
    elif page == "Financial News Intelligence":
        render_news(start, end)
    elif page == "Research Reports":
        render_research_reports(market, start, end)
    st.divider()
    footer = ("QuantScope · Synthetic public demo · Not market data, investment research, or a forecast"
              if PUBLIC_DEMO else "QuantScope · Educational analytics · Market data is delayed or historical and subject to provider availability.")
    st.caption(footer)


if __name__ == "__main__":
    main()
