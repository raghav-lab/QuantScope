"""Shared typography, formatting, and Plotly styling for dashboard pages."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

COLORS = {"teal": "#48d7c1", "green": "#72e0a3", "red": "#ff6b78", "muted": "#91a0b4",
          "navy": "#0a111d", "panel": "#111c2b", "blue": "#7398ff", "amber": "#f2c46d"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter, Segoe UI, sans-serif", color="#dce6f2", size=12),
                   margin=dict(l=14, r=16, t=36, b=14), hoverlabel=dict(bgcolor="#142238"),
                   xaxis=dict(gridcolor="rgba(143,164,190,.10)", zerolinecolor="rgba(143,164,190,.15)"),
                   yaxis=dict(gridcolor="rgba(143,164,190,.10)", zerolinecolor="rgba(143,164,190,.15)"))


def money(value: float, currency: str = "₹") -> str:
    """Format a finite amount as whole currency units."""
    return f"{currency}{value:,.0f}" if np.isfinite(value) else "—"


def percent(value: float, digits: int = 2) -> str:
    """Format a fraction as a percentage, or an em dash when undefined."""
    return f"{value * 100:.{digits}f}%" if np.isfinite(value) else "—"


def number(value: float, digits: int = 2) -> str:
    """Format a finite scalar to a fixed number of decimal places."""
    return f"{value:.{digits}f}" if np.isfinite(value) else "—"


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
    fig.update_xaxes(showline=False, zeroline=False)
    fig.update_yaxes(showline=False, zeroline=False)
    return fig
