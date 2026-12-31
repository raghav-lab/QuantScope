import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.portfolio import (monte_carlo_portfolios, optimize_portfolio,
                                            efficient_frontier, portfolio_returns, portfolio_summary)


def test_weighted_returns_and_validation():
    returns = pd.DataFrame({"A": [.1, 0], "B": [0, .2]})
    result = portfolio_returns(returns, np.array([.5, .5]))
    assert np.allclose(result.to_numpy(), [.05, .1])
    with pytest.raises(ValueError):
        portfolio_returns(returns, np.array([.7, .7]))
    missing = returns.copy()
    missing.iloc[0, 0] = np.nan
    result = portfolio_returns(missing, np.array([.5, .5]))
    assert len(result) == 1


def test_optimizers_and_monte_carlo():
    rng = np.random.default_rng(4)
    returns = pd.DataFrame(rng.normal([.0005, .0003, .0008], [.01, .02, .015], (500, 3)),
                           columns=["A", "B", "C"])
    minimum = optimize_portfolio(returns, "min_volatility")
    maximum = optimize_portfolio(returns, "max_sharpe")
    assert np.isclose(minimum.sum(), 1) and (minimum >= 0).all()
    assert np.isclose(maximum.sum(), 1) and (maximum >= 0).all()
    summary = portfolio_summary(returns, minimum)
    assert summary["annualized_volatility"] > 0
    assert summary["effective_assets"] >= 1
    assert summary["diversification_ratio"] >= 0
    simulations = monte_carlo_portfolios(returns, 200, seed=2)
    assert len(simulations) == 200
    assert np.allclose(simulations[["weight_A", "weight_B", "weight_C"]].sum(axis=1), 1)
    frontier = efficient_frontier(returns, 12)
    assert len(frontier) >= 10
    assert (frontier.annualized_volatility >= 0).all()
