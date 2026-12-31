"""Portfolio statistics, long-only optimizers, and Monte Carlo allocations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quantscope.config import TRADING_DAYS_PER_YEAR


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series | np.ndarray) -> pd.Series:
    """Weighted daily portfolio return with explicit alignment and no leverage."""
    if returns.empty:
        raise ValueError("Returns matrix is empty.")
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != returns.shape[1] or not np.isfinite(w).all():
        raise ValueError("One finite weight is required per return column.")
    if (w < -1e-9).any() or abs(w.sum() - 1) > 1e-6:
        raise ValueError("Weights must be nonnegative and sum to 1.")
    complete = returns.dropna(how="any")
    if complete.empty:
        raise ValueError("No complete return rows are available.")
    return complete.dot(w).rename("Portfolio")


def portfolio_summary(returns: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
    """Annualized historical risk and simple long-only diversification measures."""
    complete = returns.dropna(how="any")
    p = portfolio_returns(complete, weights)
    mean = float(p.mean() * TRADING_DAYS_PER_YEAR)
    vol = float(p.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    asset_vols = complete.std(ddof=1).to_numpy() * np.sqrt(TRADING_DAYS_PER_YEAR)
    weighted_asset_vol = float(np.asarray(weights, dtype=float) @ asset_vols)
    diversification_ratio = weighted_asset_vol / vol if vol > 0 else float("nan")
    effective_assets = 1 / float(np.square(weights).sum()) if np.square(weights).sum() > 0 else float("nan")
    return {"annualized_return": mean, "annualized_volatility": vol,
            "sharpe": mean / vol if vol > 0 else float("nan"),
            "diversification_ratio": diversification_ratio, "effective_assets": effective_assets}


def optimize_portfolio(returns: pd.DataFrame, objective: str = "max_sharpe") -> np.ndarray:
    """Solve a long-only, fully-invested min-volatility or max-Sharpe allocation."""
    if objective not in {"min_volatility", "max_sharpe"}:
        raise ValueError("objective must be min_volatility or max_sharpe")
    clean = returns.dropna(how="any")
    n = clean.shape[1]
    if n < 2 or len(clean) < 30:
        raise ValueError("Optimization needs at least two assets and 30 complete sessions.")
    mu = clean.mean().to_numpy() * TRADING_DAYS_PER_YEAR
    cov = clean.cov().to_numpy() * TRADING_DAYS_PER_YEAR

    def risk(w: np.ndarray) -> float:
        return float(np.sqrt(max(w @ cov @ w, 0)))

    def objective_fn(w: np.ndarray) -> float:
        vol = risk(w)
        if objective == "min_volatility":
            return vol
        return -(float(w @ mu) / vol) if vol > 1e-12 else 1e6

    result = minimize(
        objective_fn, np.repeat(1 / n, n), method="SLSQP", bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Portfolio optimizer did not converge: {result.message}")
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def monte_carlo_portfolios(
    returns: pd.DataFrame, simulations: int = 2000, seed: int = 17,
) -> pd.DataFrame:
    """Sample long-only random allocations; outputs statistics, never forecasts."""
    if simulations < 100:
        raise ValueError("Use at least 100 simulations.")
    if returns.shape[1] < 2:
        raise ValueError("At least two assets are needed.")
    clean = returns.dropna(how="any")
    if len(clean) < 30:
        raise ValueError("At least 30 complete sessions are needed.")
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(clean.shape[1]), size=simulations)
    means = clean.mean().to_numpy() * TRADING_DAYS_PER_YEAR
    cov = clean.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    annualized_returns = weights @ means
    vols = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", weights, cov, weights), 0))
    result = pd.DataFrame({"annualized_return": annualized_returns,
                           "annualized_volatility": vols,
                           "sharpe": np.divide(annualized_returns, vols,
                               out=np.full(simulations, np.nan), where=vols > 0)})
    for i, col in enumerate(clean.columns):
        result[f"weight_{col}"] = weights[:, i]
    return result


def efficient_frontier(returns: pd.DataFrame, points: int = 35) -> pd.DataFrame:
    """Minimize volatility over a grid of achievable long-only target returns."""
    clean = returns.dropna(how="any")
    n = clean.shape[1]
    if n < 2 or len(clean) < 30:
        raise ValueError("Efficient frontier needs two assets and 30 complete sessions.")
    if points < 10:
        raise ValueError("Use at least 10 frontier points.")
    expected = clean.mean().to_numpy() * TRADING_DAYS_PER_YEAR
    covariance = clean.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    targets = np.linspace(float(expected.min()), float(expected.max()), points)
    records = []
    for target in targets:
        result = minimize(
            lambda w: float(np.sqrt(max(w @ covariance @ w, 0))),
            np.repeat(1 / n, n), method="SLSQP", bounds=[(0, 1)] * n,
            constraints=[
                {"type": "eq", "fun": lambda w: w.sum() - 1},
                {"type": "ineq", "fun": lambda w, target=target: float(w @ expected - target)},
            ], options={"maxiter": 1000, "ftol": 1e-10},
        )
        if result.success:
            weights = np.clip(result.x, 0, 1)
            weights /= weights.sum()
            realized = float(weights @ expected)
            volatility = float(np.sqrt(max(weights @ covariance @ weights, 0)))
            records.append({"annualized_return": realized, "annualized_volatility": volatility,
                            "sharpe": realized / volatility if volatility > 0 else float("nan")})
    if len(records) < 2:
        raise RuntimeError("Could not construct an efficient frontier for this sample.")
    return pd.DataFrame(records).sort_values("annualized_return").reset_index(drop=True)
