"""Documented return and risk calculations with explicit edge-case handling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantscope.config import TRADING_DAYS_PER_YEAR


def daily_returns(prices: pd.Series) -> pd.Series:
    """Simple close-to-close return series; first observation is undefined."""
    return prices.astype(float).pct_change().replace([np.inf, -np.inf], np.nan).dropna()


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Growth of one unit invested, net of no costs."""
    return (1 + returns.dropna()).cumprod() - 1


def max_drawdown(returns: pd.Series) -> float:
    """Most negative peak-to-trough decline in compounded wealth."""
    clean = returns.dropna().astype(float)
    if clean.empty:
        return float("nan")
    wealth = pd.concat([pd.Series([1.0]), (1 + clean).cumprod().reset_index(drop=True)], ignore_index=True)
    drawdown = wealth / wealth.cummax() - 1
    return float(drawdown.min())


def performance_metrics(
    returns: pd.Series, *, risk_free_rate: float = 0.0, periods_per_year: int = TRADING_DAYS_PER_YEAR,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Calculate annualized statistics from periodic simple returns.

    CAGR compounds observed returns over the actual number of samples. Sharpe
    uses sample standard deviation; Sortino uses downside RMS versus daily rf.
    Historical VaR/CVaR are reported as positive loss magnitudes.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if risk_free_rate <= -1:
        raise ValueError("risk_free_rate must be greater than -100% per year")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be at least 1")
    r = returns.dropna().astype(float)
    if not np.isfinite(r).all():
        r = r.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(r)
    empty = {key: float("nan") for key in (
        "total_return", "cagr", "annualized_volatility", "sharpe", "sortino",
        "max_drawdown", "historical_var", "historical_cvar",
    )}
    if not n:
        return {**empty, "observations": 0}
    wealth = float(np.prod(1 + r.to_numpy()))
    total = wealth - 1
    cagr = -1.0 if wealth == 0 else wealth ** (periods_per_year / n) - 1 if wealth > 0 else float("nan")
    daily_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = r - daily_rf
    vol = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else float("nan")
    std_excess = excess.std(ddof=1)
    sharpe = float(excess.mean() / std_excess * np.sqrt(periods_per_year)) if n > 1 and std_excess > 1e-12 else float("nan")
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2))) if n else float("nan")
    sortino = float(excess.mean() / downside_dev * np.sqrt(periods_per_year)) if downside_dev > 1e-12 else float("nan")
    threshold = float(r.quantile(1 - confidence))
    tail = r[r <= threshold]
    return {
        "observations": n, "total_return": float(total), "cagr": float(cagr),
        "annualized_volatility": vol, "sharpe": sharpe, "sortino": sortino,
        "max_drawdown": max_drawdown(r), "historical_var": float(-threshold),
        "historical_cvar": float(-tail.mean()) if not tail.empty else float("nan"),
    }


def beta(asset_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Sample covariance(asset, benchmark) / sample variance(benchmark)."""
    aligned = pd.concat([asset_returns.rename("asset"), benchmark_returns.rename("benchmark")], axis=1).dropna()
    if len(aligned) < 2 or aligned["benchmark"].var(ddof=1) == 0:
        return float("nan")
    return float(aligned["asset"].cov(aligned["benchmark"]) / aligned["benchmark"].var(ddof=1))
