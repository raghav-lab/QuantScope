"""Historical and hypothetical portfolio stress tests with reproducible paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


HISTORICAL_SCENARIOS = {
    "2008 financial crisis": ("2008-09-01", "2009-03-31"),
    "2020 COVID-19 crash": ("2020-02-20", "2020-03-31"),
    "2022 market correction": ("2022-01-01", "2022-12-31"),
}


@dataclass(frozen=True)
class StressResult:
    """Path summary and terminal outcomes from one explicitly configured run."""

    method: str
    seed: int
    horizon: int
    simulated_returns: np.ndarray
    max_drawdowns: np.ndarray
    fan_chart: pd.DataFrame
    var_loss: float
    cvar_loss: float
    probability_loss: float
    recovery_sessions: np.ndarray
    asset_contributions: pd.Series


def validate_weights(returns: pd.DataFrame, weights: pd.Series | np.ndarray) -> np.ndarray:
    """Align long-only, fully invested weights to the return columns."""
    if isinstance(weights, pd.Series):
        if not set(returns.columns).issubset(weights.index):
            raise ValueError("A weight is required for every return column.")
        values = weights.reindex(returns.columns).to_numpy(dtype=float)
    else:
        values = np.asarray(weights, dtype=float).reshape(-1)
    if len(values) != returns.shape[1] or not np.isfinite(values).all():
        raise ValueError("Weights must contain one finite value per asset.")
    if (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-8):
        raise ValueError("Weights must be nonnegative and sum to one.")
    return values


def _validated_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] < 1 or len(returns) < 2:
        raise ValueError("At least two return rows and one asset are required.")
    frame = returns.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(axis=0, how="any")
    if len(frame) < 2 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Returns must contain at least two complete finite rows.")
    if (frame <= -1).any(axis=None):
        raise ValueError("Simple asset returns cannot be less than or equal to -100%.")
    return frame


def historical_scenario(returns: pd.DataFrame, weights: pd.Series | np.ndarray,
                        start: str | pd.Timestamp, end: str | pd.Timestamp) -> dict[str, object]:
    """Replay an observed return window as a constant-mix portfolio path."""
    frame = _validated_returns(returns)
    values = validate_weights(frame, weights)
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    window = frame.loc[(frame.index >= begin) & (frame.index <= finish)]
    if window.empty:
        raise ValueError("No observed returns fall inside this historical scenario window.")
    daily = window.to_numpy() @ values
    wealth = np.cumprod(1 + daily)
    peaks = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    drawdown = wealth / peaks - 1
    losses = -window.to_numpy() * values
    contribution = pd.Series(losses.sum(axis=0), index=frame.columns, name="cumulative_loss_contribution")
    return {"start": window.index[0], "end": window.index[-1], "observations": len(window),
            "daily_returns": pd.Series(daily, index=window.index, name="portfolio_return"),
            "total_return": float(wealth[-1] - 1), "max_drawdown": float(drawdown.min()),
            "asset_loss_contributions": contribution}


def apply_hypothetical_shock(weights: pd.Series | np.ndarray, shocks: MappingLike) -> dict[str, object]:
    """Apply explicit one-period asset returns and report weighted loss attribution."""
    if not shocks:
        raise ValueError("At least one ticker shock is required.")
    names = list(shocks)
    values = (weights.reindex(names).to_numpy(dtype=float) if isinstance(weights, pd.Series)
              else np.asarray(weights, dtype=float))
    if values.ndim != 1 or len(values) != len(names) or not np.isfinite(values).all():
        raise ValueError("Weights must match shock assets and be finite.")
    if (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-8):
        raise ValueError("Weights must be nonnegative and sum to one.")
    asset_returns = np.asarray([shocks[name] for name in names], dtype=float)
    if not np.isfinite(asset_returns).all() or (asset_returns <= -1).any():
        raise ValueError("Each asset shock must be finite and greater than -100%.")
    weighted = values * asset_returns
    return {"portfolio_return": float(weighted.sum()), "asset_returns": pd.Series(asset_returns, index=names),
            "loss_contributions": pd.Series(-weighted, index=names, name="loss_contribution")}


MappingLike = dict[str, float] | pd.Series


def _sample_paths(frame: pd.DataFrame, simulations: int, horizon: int, method: str,
                  block_size: int, seed: int, correlation_stress: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = frame.to_numpy(dtype=float)
    if method == "historical_bootstrap":
        indices = rng.integers(0, len(values), size=(simulations, horizon))
        return values[indices]
    if method == "block_bootstrap":
        if block_size < 2:
            raise ValueError("block_size must be at least two sessions.")
        blocks = int(np.ceil(horizon / block_size))
        starts = rng.integers(0, max(1, len(values) - block_size + 1), size=(simulations, blocks))
        offsets = np.arange(block_size)
        indices = (starts[:, :, None] + offsets[None, None, :]) % len(values)
        return values[indices].reshape(simulations, -1, values.shape[1])[:, :horizon, :]
    if method == "correlated_normal":
        log_values = np.log1p(values)
        mean = log_values.mean(axis=0)
        covariance = np.cov(log_values, rowvar=False, ddof=1)
        covariance = np.atleast_2d(covariance)
        if correlation_stress:
            standard_deviation = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
            correlation = covariance / np.outer(standard_deviation, standard_deviation)
            target = correlation * (1 - correlation_stress) + np.ones_like(correlation) * correlation_stress
            covariance = target * np.outer(standard_deviation, standard_deviation)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        scale = max(float(np.max(np.abs(eigenvalues))), 1e-12)
        factor = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, scale * 1e-12)))
        draws = rng.standard_normal((simulations, horizon, values.shape[1]))
        return np.expm1(draws @ factor.T + mean)
    raise ValueError("method must be historical_bootstrap, block_bootstrap, or correlated_normal.")


def simulate_stress(
    returns: pd.DataFrame,
    weights: pd.Series | np.ndarray,
    *,
    simulations: int = 5000,
    horizon: int = 21,
    method: str = "block_bootstrap",
    block_size: int = 5,
    seed: int = 17,
    shocks: MappingLike | None = None,
    confidence: float = .95,
    volatility_multiplier: float = 1.0,
    additional_cost_bps: float = 0.0,
    correlation_stress: float = 0.0,
) -> StressResult:
    """Simulate constant-mix portfolio paths from historical observations.

    The normal method uses a symmetric covariance eigendecomposition and clips
    tiny negative eigenvalues caused by finite-sample numerical noise. The
    bootstrap methods preserve cross-asset dependence; block bootstrap also
    carries short-run serial dependence. None is a forecast model.
    """
    frame = _validated_returns(returns)
    allocation = validate_weights(frame, weights)
    if simulations < 100 or horizon < 1 or block_size < 2:
        raise ValueError("Use at least 100 simulations, a positive horizon, and block_size >= 2.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")
    if not np.isfinite(volatility_multiplier) or volatility_multiplier <= 0:
        raise ValueError("volatility_multiplier must be finite and positive.")
    if not np.isfinite(additional_cost_bps) or not 0 <= additional_cost_bps < 10_000:
        raise ValueError("additional_cost_bps must be between zero and 10,000.")
    if not 0 <= correlation_stress <= 1:
        raise ValueError("correlation_stress must be between zero and one.")
    if correlation_stress and method != "correlated_normal":
        raise ValueError("Correlation breakdown is only supported by correlated_normal simulations.")
    if shocks and not set(shocks).issubset(frame.columns):
        raise ValueError("Scenario shock tickers must be present in the return columns.")
    paths = _sample_paths(frame, simulations, horizon, method, block_size, seed, correlation_stress)
    if volatility_multiplier != 1.0:
        log_paths = np.log1p(paths)
        log_mean = np.log1p(frame.to_numpy()).mean(axis=0)
        paths = np.expm1(log_mean + (log_paths - log_mean) * volatility_multiplier)
    if shocks:
        shock_vector = np.asarray([float(shocks.get(name, 0.0)) for name in frame.columns])
        if not np.isfinite(shock_vector).all() or (shock_vector <= -1).any():
            raise ValueError("Scenario shocks must be finite and greater than -100%.")
        paths[:, 0, :] = (1 + paths[:, 0, :]) * (1 + shock_vector) - 1
    daily_portfolio = paths @ allocation
    if additional_cost_bps:
        daily_portfolio[:, 0] = (1 + daily_portfolio[:, 0]) * (1 - additional_cost_bps / 10_000) - 1
    wealth = np.cumprod(1 + daily_portfolio, axis=1)
    full_wealth = np.concatenate([np.ones((simulations, 1)), wealth], axis=1)
    peaks = np.maximum.accumulate(full_wealth, axis=1)
    drawdowns = full_wealth / peaks - 1
    max_drawdowns = drawdowns.min(axis=1)
    terminal_returns = wealth[:, -1] - 1
    loss = -terminal_returns
    var_loss = float(np.quantile(loss, confidence))
    cvar_loss = float(loss[loss >= var_loss].mean())
    recovery = np.full(simulations, np.nan)
    had_drawdown = (full_wealth < 1).any(axis=1)
    for row in np.flatnonzero(had_drawdown):
        first_below = int(np.flatnonzero(full_wealth[row] < 1)[0])
        recovered = np.flatnonzero(full_wealth[row, first_below + 1:] >= 1)
        if len(recovered):
            recovery[row] = float(recovered[0] + 1)
    fan = pd.DataFrame({"session": np.arange(horizon + 1),
        "p05": np.r_[1.0, np.quantile(wealth, .05, axis=0)],
        "p25": np.r_[1.0, np.quantile(wealth, .25, axis=0)],
        "median": np.r_[1.0, np.quantile(wealth, .50, axis=0)],
        "p75": np.r_[1.0, np.quantile(wealth, .75, axis=0)],
        "p95": np.r_[1.0, np.quantile(wealth, .95, axis=0)]})
    contribution = pd.Series(-allocation * frame.mean().to_numpy() * horizon,
                             index=frame.columns, name="expected_loss_contribution")
    return StressResult(method, seed, horizon, terminal_returns, max_drawdowns, fan, var_loss, cvar_loss,
                        float(np.mean(terminal_returns < 0)), recovery, contribution)


def sensitivity_table(weights: pd.Series | np.ndarray, asset_names: list[str], *, shock: float = -.01) -> pd.DataFrame:
    """Show first-order portfolio-return change from an isolated asset shock."""
    allocation = np.asarray(weights, dtype=float)
    if len(allocation) != len(asset_names) or not np.isfinite(allocation).all():
        raise ValueError("Weights must match asset_names and be finite.")
    if (allocation < 0).any() or not np.isclose(allocation.sum(), 1, atol=1e-8):
        raise ValueError("Weights must be nonnegative and sum to one.")
    if not np.isfinite(shock) or shock <= -1:
        raise ValueError("shock must be finite and greater than -100%.")
    return pd.DataFrame({"Ticker": asset_names, "Weight": allocation,
        "Asset shock": shock, "Portfolio return contribution": allocation * shock})
