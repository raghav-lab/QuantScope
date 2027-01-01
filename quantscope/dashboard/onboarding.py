"""Beginner onboarding and glossary content for QuantScope."""

from __future__ import annotations

import streamlit as st

TOUR_STEPS = [
    ("Welcome to QuantScope", "Explore market behavior, practice virtual trades, and inspect how models and risk tools work. Prices in practice mode are generated examples.", "dashboard"),
    ("Virtual money", "A simulation starts with a virtual balance. Trades update that balance and holdings; no brokerage account or real order is involved.", "time-machine"),
    ("Start a simulation", "Choose Quick Start to use three practice stocks, ₹5,00,000, a generated benchmark, and a two-year starting window.", "time-machine"),
    ("Schedule a virtual trade", "Pick a stock, enter shares, and review the estimated value and costs before scheduling a buy or sell.", "time-machine"),
    ("Advance one day", "A trade placed after a close is pending until the next available session open. Advance the clock to see whether it fills.", "time-machine"),
    ("Compare and understand risk", "Use Human vs AI to compare this session's strategies, then explore drawdown and simulated loss ranges.", "human-vs-ai"),
    ("Explore the research", "The ML, explanation, reliability, news, and methodology pages show what the system measures and where the evidence ends.", "machine-learning"),
]

GLOSSARY = [
    {"term": "Stock", "simple": "A small ownership share in a company.",
     "example": "One share represents a small fraction of the company; its quoted price can move up or down.", "page": "stock-explorer"},
    {"term": "Equity", "simple": "Ownership in a company, often represented by shares.",
     "example": "Equity investors share in price changes, but they can lose money if the value falls.", "page": "stock-explorer"},
    {"term": "Market index", "simple": "A calculated basket used to summarize a group of securities.",
     "example": "A broad index can serve as a comparison for a stock or portfolio.", "page": "market-overview"},
    {"term": "Portfolio", "simple": "A collection of investments or virtual holdings.",
     "example": "Holding several stocks creates a portfolio whose return combines each holding's movement.", "page": "portfolio-optimizer"},
    {"term": "Benchmark", "simple": "A reference used to compare a portfolio or strategy.",
     "example": "A simulated stock basket can be compared with a generated market-index path.", "page": "human-vs-ai"},
    {"term": "Virtual trading", "simple": "Practicing order decisions with simulated money instead of real funds.",
     "example": "A scheduled virtual buy changes the simulation ledger after its next eligible opening price.", "page": "time-machine"},
    {"term": "Moving average", "simple": "The average of recent closing prices over a chosen number of sessions.",
     "example": "A 20-session average smooths short-term price movement; it does not predict the next price.",
     "formula": "MAₙ(t) = (Pₜ + Pₜ₋₁ + … + Pₜ₋ₙ₊₁) / n", "page": "stock-explorer"},
    {"term": "RSI", "simple": "A 0–100 momentum indicator based on recent gains and losses.",
     "example": "An RSI reading above 70 describes strong recent upward momentum; it is not a sell instruction.",
     "formula": "RSI = 100 − 100 / (1 + average gain / average loss)", "page": "stock-explorer"},
    {"term": "MACD", "simple": "The difference between a shorter and a longer exponential moving average.",
     "example": "Researchers compare the MACD line with its signal average to describe trend changes.",
     "formula": "MACD = EMA₁₂ − EMA₂₆", "page": "stock-explorer"},
    {"term": "Backtesting", "simple": "Applying a trading rule to earlier data to inspect how it would have behaved.",
     "example": "A historical backtest can include next-open fills and estimated fees, but it cannot guarantee future results.", "page": "strategy-backtesting"},
    {"term": "Volatility", "simple": "A summary of how widely returns have varied.",
     "example": "Two portfolios can have the same return but different volatility; higher volatility means a less steady path.",
     "formula": "Annualized volatility = daily return standard deviation × √252", "page": "risk-analytics"},
    {"term": "Drawdown", "simple": "A decline from an earlier peak in portfolio value.",
     "example": "A fall from ₹1,00,000 to ₹75,000 is a 25% drawdown from that peak.",
     "formula": "Drawdownₜ = valueₜ / prior peakₜ − 1", "page": "risk-analytics"},
    {"term": "Sharpe ratio", "simple": "Historical excess return relative to the variation in returns.",
     "example": "A higher historical ratio can mean more return per unit of measured volatility in that sample.",
     "formula": "Sharpe = mean excess return / standard deviation", "page": "risk-analytics"},
    {"term": "Sortino ratio", "simple": "Historical return relative to downside variation.",
     "example": "It focuses the denominator on negative-return variation rather than all variation.", "page": "risk-analytics"},
    {"term": "CAGR", "simple": "A compounded yearly rate that summarizes a multi-year change.",
     "example": "It compresses a bumpy path into a yearly rate; it does not describe the path's ups and downs.",
     "formula": "CAGR = (ending value / starting value)^(1 / years) − 1", "page": "stock-explorer"},
    {"term": "Beta", "simple": "A historical measure of how an asset's returns moved with a benchmark.",
     "example": "A beta near 1 means similar measured sensitivity in the sample, not guaranteed future behavior.",
     "formula": "β = covariance(asset, benchmark) / variance(benchmark)", "page": "risk-analytics"},
    {"term": "Value at Risk (VaR)", "simple": "A sample-based loss cutoff at a selected confidence level.",
     "example": "95% historical daily VaR uses the 5th-percentile observed daily return as a loss threshold.", "page": "risk-analytics"},
    {"term": "Conditional VaR", "simple": "The average loss in the sample at or beyond the VaR cutoff.",
     "example": "It summarizes the worse tail observations in the selected historical sample.", "page": "risk-analytics"},
    {"term": "Correlation", "simple": "A measure of how two return series moved together in a sample.",
     "example": "A correlation near zero does not mean the assets are risk-free or unrelated in every period.", "page": "portfolio-optimizer"},
    {"term": "Diversification", "simple": "Combining holdings whose returns do not move in exactly the same way.",
     "example": "A mix of less-correlated assets may reduce historical portfolio variation; it cannot remove all risk.", "page": "portfolio-optimizer"},
    {"term": "Monte Carlo simulation", "simple": "Repeatedly generating possible paths from stated assumptions.",
     "example": "QuantScope's stress page samples return paths; those paths are conditional scenarios, not forecasts.", "page": "stress-simulator"},
    {"term": "Machine learning", "simple": "A method that fits patterns in earlier examples to make estimates on later data.",
     "example": "QuantScope tests whether trailing price features help classify the next-session direction.", "page": "machine-learning"},
    {"term": "Feature engineering", "simple": "Turning raw observations into model inputs.",
     "example": "A trailing moving-average gap summarizes price relative to recent history.", "page": "machine-learning"},
    {"term": "Accuracy", "simple": "The share of predictions that match their labels.",
     "example": "If 70 of 100 predictions are right, accuracy is 70%; class imbalance can make this misleading.",
     "formula": "Accuracy = correct predictions / all predictions", "page": "machine-learning"},
    {"term": "F1-score", "simple": "A balance between precision and recall.",
     "example": "F1 can help compare models when positive and negative examples are unevenly distributed.",
     "formula": "F1 = 2 × precision × recall / (precision + recall)", "page": "machine-learning"},
    {"term": "Calibration", "simple": "Whether predictions assigned a probability match observed frequencies over many cases.",
     "example": "Among many predictions near 60%, a calibrated model would be right about 60% of the time.", "page": "model-reliability"},
    {"term": "Overfitting", "simple": "Learning quirks of training examples that do not carry into later data.",
     "example": "A strategy with many tuned thresholds can look strong in development and weak on later observations.", "page": "machine-learning"},
    {"term": "Data leakage", "simple": "Using information during model building that would not have been known at prediction time.",
     "example": "Scaling all dates before a time split can leak future distribution information into training.", "page": "methodology"},
    {"term": "SHAP", "simple": "A method that attributes a model output to its input features relative to a background dataset.",
     "example": "A positive attribution pushes the fitted model's output higher on its stated scale; it is not a cause.", "page": "ai-explanations"},
    {"term": "FinBERT", "simple": "A BERT language model adapted to classify financial-text sentiment.",
     "example": "It can label permitted imported headlines as positive, negative, or neutral; no headlines are bundled.", "page": "news-sentiment"},
    {"term": "Feature drift", "simple": "A change in the distribution of model inputs compared with a reference sample.",
     "example": "A shift in recent volatility inputs is a warning to review data conditions, not proof that accuracy fell.", "page": "model-reliability"},
]


def render_guided_tour(pages: dict[str, st.Page]) -> None:
    st.session_state.setdefault("qs_tour_step", 0)
    st.session_state.setdefault("qs_tour_dismissed", False)
    if st.session_state["qs_tour_dismissed"]:
        if st.button("Restart the 60-second tour", key="qs_tour_restart"):
            st.session_state["qs_tour_step"] = 0
            st.session_state["qs_tour_dismissed"] = False
            st.rerun()
        return
    step = int(st.session_state["qs_tour_step"])
    heading, copy, page_key = TOUR_STEPS[step]
    with st.container(border=True):
        top, link = st.columns([3, 1])
        top.markdown(f"**60-second tour · Step {step + 1} of {len(TOUR_STEPS)}**")
        if page_key != "dashboard":
            link.page_link(pages[page_key], label="Open this tool", width="stretch")
        st.progress((step + 1) / len(TOUR_STEPS), text=heading)
        st.write(copy)
        previous, next_step, skip = st.columns([1, 1, 1])
        if previous.button("Previous", disabled=step == 0, key="qs_tour_previous"):
            st.session_state["qs_tour_step"] = step - 1
            st.rerun()
        next_label = "Finish tour" if step == len(TOUR_STEPS) - 1 else "Next"
        if next_step.button(next_label, type="primary", key="qs_tour_next"):
            if step == len(TOUR_STEPS) - 1:
                st.session_state["qs_tour_dismissed"] = True
            else:
                st.session_state["qs_tour_step"] = step + 1
            st.rerun()
        if skip.button("Skip tour", key="qs_tour_skip"):
            st.session_state["qs_tour_dismissed"] = True
            st.rerun()


def render_glossary(pages: dict[str, st.Page]) -> None:
    st.markdown('<div class="qs-kicker">LEARN / QUICK REFERENCE</div>', unsafe_allow_html=True)
    st.title("Learn Finance")
    st.markdown("Short explanations and examples for the terms used throughout QuantScope.")
    query = st.text_input("Search terms", placeholder="Try: drawdown, F1, volatility", key="qs_glossary_search")
    normalized = query.strip().casefold()
    matches = [item for item in GLOSSARY if normalized in " ".join(
        str(value) for value in item.values()).casefold()]
    st.caption(f"Showing {len(matches)} of {len(GLOSSARY)} terms. Examples are educational and do not describe a recommended trade.")
    if not matches:
        st.info("No glossary terms match that search. Try a shorter word or another spelling.")
        return
    for item in matches:
        with st.expander(item["term"]):
            st.write(item["simple"])
            st.markdown(f"**Example:** {item['example']}")
            if item.get("formula"):
                st.code(item["formula"])
            destination = item.get("page")
            if destination and destination in pages:
                st.page_link(pages[destination], label=f"Explore {pages[destination].title}", width="content")
