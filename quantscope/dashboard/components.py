"""Shared typography, formatting, and Plotly styling for dashboard pages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

COLORS = {"teal": "#2dd4bf", "green": "#34d399", "red": "#fb7185", "muted": "#94a3b8",
          "navy": "#080d16", "panel": "#111b2b", "blue": "#818cf8", "amber": "#fbbf24"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter, Segoe UI, sans-serif", color="#cbd5e1", size=12),
                   margin=dict(l=24, r=18, t=48, b=28),
                   hoverlabel=dict(bgcolor="#162236", font_color="#f1f5f9"),
                   xaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.18)"),
                   yaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.18)"))


def format_inr(value: float, decimals: int = 2) -> str:
    """Format a number using Indian digit grouping and an explicit rupee sign."""
    if not np.isfinite(value):
        return "—"
    decimals = max(0, min(int(decimals), 6))
    sign = "−" if value < 0 else ""
    rendered = f"{abs(value):.{decimals}f}"
    whole, dot, fraction = rendered.partition(".")
    if len(whole) > 3:
        groups = [whole[-3:]]
        whole = whole[:-3]
        while whole:
            groups.append(whole[-2:])
            whole = whole[:-2]
        integer = ",".join(reversed(groups))
    else:
        integer = whole
    suffix = f".{fraction}" if dot else ""
    return f"{sign}₹{integer}{suffix}"


def money(value: float, currency: str = "₹") -> str:
    """Format a finite amount in Indian grouping, without paise."""
    rendered = format_inr(value, 0)
    return rendered if currency == "₹" or rendered == "—" else rendered.replace("₹", currency, 1)


def percent(value: float, digits: int = 2) -> str:
    """Format a fraction as a percentage, or an em dash when undefined."""
    if not np.isfinite(value):
        return "—"
    rendered = f"{abs(value) * 100:.{digits}f}%"
    return f"−{rendered}" if value < 0 else rendered


def signed_percent(value: float, digits: int = 2) -> str:
    """Format a percentage with an explicit positive sign and Unicode minus."""
    rendered = percent(value, digits)
    return f"+{rendered}" if np.isfinite(value) and value > 0 else rendered


def number(value: float, digits: int = 2) -> str:
    """Format a finite scalar to a fixed number of decimal places."""
    return f"{value:.{digits}f}" if np.isfinite(value) else "—"


def metric_grid(items: list[tuple[str, str, str | None, str | None]], columns: int = 2) -> None:
    """Render compact, readable metric groups with optional deltas and explanations."""
    width = max(1, min(int(columns), 3))
    for offset in range(0, len(items), width):
        row = st.columns(width)
        for column, (label, value, delta, explanation) in zip(row, items[offset:offset + width]):
            column.metric(label, value, delta, help=explanation)


def title(kicker: str, heading: str, description: str) -> None:
    """Render a consistent eyebrow, page heading, and supporting sentence."""
    st.markdown(f'<div class="qs-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(heading)
    st.markdown(f'<div class="qs-subtitle">{description}</div>', unsafe_allow_html=True)


def style_plot(fig: go.Figure, height: int = 390) -> go.Figure:
    """Apply common dark-theme chart layout and a responsive height."""
    fig.update_layout(**PLOT_LAYOUT, height=height, hovermode="x unified", legend=dict(
        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
        bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(showline=False, zeroline=False, automargin=True, tickformat="%b %Y",
                     hoverformat="%d %b %Y")
    fig.update_yaxes(showline=False, zeroline=False, automargin=True)
    return fig


def adaptive_date_axis(fig: go.Figure, dates) -> go.Figure:
    """Use day labels on short replay windows and month labels on long histories."""
    values = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce")).dropna()
    if not values.empty:
        span_days = (values.max() - values.min()).days
        axis_options = {"tickformat": "%d %b" if span_days <= 62 else "%b %Y",
                        "hoverformat": "%d %b %Y"}
        if span_days <= 62:
            axis_options["dtick"] = 86_400_000
        fig.update_xaxes(**axis_options)
    return fig
