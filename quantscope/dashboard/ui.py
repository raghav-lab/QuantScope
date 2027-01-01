"""Reusable, page-local controls and presentation helpers for the Streamlit UI."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from quantscope.config import DEFAULT_TICKERS, MIN_DATA_DATE, PUBLIC_DEMO
from quantscope.data.market_data import MarketData, get_active_market_data, import_csv_data


@st.cache_data(ttl=900, show_spinner=False)
def cached_market_data(ticker: str, start: date, end: date, force_refresh: bool = False) -> MarketData:
    """Cache the active provider or synthetic source for a single page selection."""
    return get_active_market_data(ticker, start, end, force_refresh=force_refresh)


def beginner_mode() -> bool:
    return st.session_state.get("qs_experience_mode", "Beginner") == "Beginner"


def instrument_name(ticker: str) -> str:
    """Return a human-readable label while preserving the internal symbol."""
    names = {symbol: label for label, symbol in DEFAULT_TICKERS.items()}
    return names.get(str(ticker).upper(), str(ticker))


def default_history() -> tuple[date, date]:
    today = date.today()
    end = today - timedelta(days=1)
    floor = date.fromisoformat(MIN_DATA_DATE)
    return max(floor, end - timedelta(days=365 * 3)), end


def render_market_context(scope: str) -> tuple[MarketData | None, date, date]:
    """Render compact ticker/date controls beside a page and load only on demand."""
    today = date.today()
    default_start, default_end = default_history()
    state_key = f"qs_market_selection_{scope}"
    labels = list(DEFAULT_TICKERS)
    default_label = labels[0]
    if PUBLIC_DEMO:
        st.session_state.setdefault(state_key, {
            "ticker": DEFAULT_TICKERS[default_label],
            "start": default_start,
            "end": default_end,
        })
    saved = st.session_state.get(state_key, {})
    saved_ticker = saved.get("ticker", DEFAULT_TICKERS[default_label])
    selected_label = next((label for label, ticker in DEFAULT_TICKERS.items()
                           if ticker == saved_ticker), default_label)
    low = date.fromisoformat(MIN_DATA_DATE)
    start_default = saved.get("start", default_start)
    end_default = saved.get("end", default_end)

    with st.container(border=True):
        st.markdown("**Choose data for this view**")
        with st.form(f"qs_market_form_{scope}"):
            label = st.selectbox("Practice stock" if PUBLIC_DEMO and beginner_mode() else "Instrument",
                                 labels, index=labels.index(selected_label), key=f"qs_ticker_{scope}")
            start_col, end_col = st.columns(2)
            start = start_col.date_input("From", value=start_default, min_value=low,
                                         max_value=today, format="DD/MM/YYYY", key=f"qs_start_{scope}")
            end = end_col.date_input("Through", value=end_default, min_value=low,
                                     max_value=today, format="DD/MM/YYYY", key=f"qs_end_{scope}")
            custom_ticker = ""
            refresh = False
            if not PUBLIC_DEMO and not beginner_mode():
                custom_ticker = st.text_input("Exchange ticker", placeholder="e.g. LT.NS",
                                              key=f"qs_custom_ticker_{scope}")
                refresh = st.checkbox("Refresh provider cache", key=f"qs_refresh_{scope}")
            submitted = st.form_submit_button("Load this view", type="primary", width="stretch")
        if submitted:
            if end <= start:
                st.error("Choose an end date after the start date.")
                st.session_state.pop(state_key, None)
            else:
                st.session_state[state_key] = {
                    "ticker": custom_ticker.strip().upper() or DEFAULT_TICKERS[label],
                    "start": start,
                    "end": end,
                    "refresh": bool(refresh),
                }
                saved = st.session_state[state_key]
                saved_ticker = saved["ticker"]
                start_default, end_default = start, end
        st.caption("Generated practice prices; not market data." if PUBLIC_DEMO else
                   "Local research mode supports permitted historical data and user-provided files.")
        with st.expander("Upload permitted historical prices"):
            uploaded = st.file_uploader("CSV price history", type=["csv"], key=f"qs_csv_{scope}",
                help="Date, Open, High, Low, Close and Volume. Only upload data you are allowed to use.")

    if submitted and end <= start:
        return None, start_default, end_default
    saved = st.session_state.get(state_key)
    if not saved:
        st.info("Choose an instrument and date range, then load this view.")
        return None, default_start, default_end
    ticker = saved["ticker"]
    begin, finish = saved["start"], saved["end"]
    if uploaded is not None:
        try:
            imported = import_csv_data(uploaded.getvalue(), ticker)
            filtered = imported.frame.loc[(imported.frame.index.date >= begin) &
                                          (imported.frame.index.date <= finish)]
            market = MarketData(imported.ticker, filtered, imported.source, None, False)
        except Exception as exc:
            st.error(f"The CSV could not be loaded: {exc}")
            return None, begin, finish
    else:
        try:
            market = cached_market_data(ticker, begin, finish, saved.get("refresh", False))
        except Exception as exc:
            st.error(f"Market data is unavailable: {exc}")
            return None, begin, finish
    st.caption(f"{instrument_name(market.ticker)} · {len(market.frame):,} sessions · {market.source}" +
               (" · stale cache" if market.stale else ""))
    return market, begin, finish


def render_period_context(scope: str) -> tuple[date, date]:
    """Offer an optional date window without filling the global sidebar."""
    default_start, default_end = default_history()
    state_key = f"qs_period_selection_{scope}"
    selected = st.session_state.get(state_key, (default_start, default_end))
    with st.expander("Analysis window", expanded=not beginner_mode()):
        with st.form(f"qs_period_form_{scope}"):
            from_col, through_col = st.columns(2)
            start = from_col.date_input("From", value=selected[0],
                min_value=date.fromisoformat(MIN_DATA_DATE), max_value=date.today(),
                format="DD/MM/YYYY", key=f"qs_period_from_{scope}")
            end = through_col.date_input("Through", value=selected[1],
                min_value=date.fromisoformat(MIN_DATA_DATE), max_value=date.today(),
                format="DD/MM/YYYY", key=f"qs_period_through_{scope}")
            submitted = st.form_submit_button("Apply window", width="stretch")
        if submitted:
            if end <= start:
                st.error("Choose an end date after the start date.")
            else:
                selected = (start, end)
                st.session_state[state_key] = selected
    start, end = selected
    st.caption(f"{start:%d %b %Y} to {end:%d %b %Y}")
    return start, end
