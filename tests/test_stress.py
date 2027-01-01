import numpy as np
import pandas as pd
import pytest

from quantscope.risk.stress import (
    apply_hypothetical_shock,
    historical_scenario,
    sensitivity_table,
    simulate_stress,
)


def test_historical_scenario_matches_hand_compounded_constant_mix_returns():
    index = pd.bdate_range("2024-01-02", periods=3)
    returns = pd.DataFrame({"A": [.10, -.10, .05], "B": [0, .20, -.02]}, index=index)
    scenario = historical_scenario(returns, pd.Series({"A": .5, "B": .5}), index[0], index[1])
    expected = (1 + .05) * (1 + .05) - 1
    assert scenario["observations"] == 2
    assert np.isclose(scenario["total_return"], expected)
    assert scenario["max_drawdown"] == 0


def test_hypothetical_shock_contributions_and_sensitivity_are_explicit():
    scenario = apply_hypothetical_shock(pd.Series({"A": .6, "B": .4}), {"A": -.2, "B": -.1})
    assert np.isclose(scenario["portfolio_return"], -.16)
    assert np.isclose(scenario["loss_contributions"].sum(), .16)
    table = sensitivity_table([.6, .4], ["A", "B"], shock=-.1)
    assert np.isclose(table["Portfolio return contribution"].sum(), -.1)
    with pytest.raises(ValueError, match="sum to one"):
        apply_hypothetical_shock([.7, .4], {"A": -.2, "B": -.1})


def test_bootstrap_simulations_are_seeded_and_return_fan_var_cvar_and_recovery():
    rng = np.random.default_rng(42)
    shared = rng.normal(0, .01, 500)
    returns = pd.DataFrame({"A": shared + rng.normal(0, .005, 500),
                            "B": shared * .7 + rng.normal(0, .006, 500)})
    weights = pd.Series({"B": .4, "A": .6})
    for method in ("historical_bootstrap", "block_bootstrap", "correlated_normal"):
        first = simulate_stress(returns, weights, simulations=300, horizon=10, method=method,
                                block_size=3, seed=7)
        second = simulate_stress(returns, weights, simulations=300, horizon=10, method=method,
                                 block_size=3, seed=7)
        assert np.array_equal(first.simulated_returns, second.simulated_returns)
        assert first.fan_chart.shape == (11, 6)
        assert first.var_loss <= first.cvar_loss
        assert first.recovery_sessions.shape == (300,)
        assert np.isfinite(first.simulated_returns).all()


def test_covariance_and_weight_validation_fail_safely():
    returns = pd.DataFrame({"A": [.01, .02, .03], "B": [.01, .02, .03]})
    result = simulate_stress(returns, [.5, .5], simulations=100, horizon=2,
                             method="correlated_normal", seed=1)
    assert np.isfinite(result.simulated_returns).all()
    with pytest.raises(ValueError, match="sum to one"):
        simulate_stress(returns, [.2, .2], simulations=100)
    with pytest.raises(ValueError, match="finite rows"):
        simulate_stress(pd.DataFrame({"A": [np.nan, .1]}), [1.0], simulations=100)


def test_hypothetical_crash_is_one_time_and_cost_is_charged_once():
    returns = pd.DataFrame({"A": np.zeros(50), "B": np.zeros(50)})
    result = simulate_stress(returns, [.5, .5], simulations=100, horizon=4,
        method="historical_bootstrap", shocks={"A": -.2, "B": -.2}, additional_cost_bps=100)
    assert np.allclose(result.simulated_returns, -.208)
    assert np.allclose(result.max_drawdowns, -.208)


def test_volatility_and_correlation_stress_validate_method_and_seed_paths():
    rng = np.random.default_rng(5)
    returns = pd.DataFrame({"A": rng.normal(0, .01, 100), "B": rng.normal(0, .01, 100)})
    result = simulate_stress(returns, [.5, .5], simulations=100, horizon=5,
        method="correlated_normal", volatility_multiplier=2, correlation_stress=.75, seed=9)
    assert np.isfinite(result.simulated_returns).all()
    with pytest.raises(ValueError, match="only supported"):
        simulate_stress(returns, [.5, .5], simulations=100, method="block_bootstrap", correlation_stress=.5)
    with pytest.raises(ValueError, match="tickers must be present"):
        simulate_stress(returns, [.5, .5], simulations=100, shocks={"OTHER": -.1})


def test_historical_scenario_requires_actual_observations():
    returns = pd.DataFrame({"A": [.01, -.02]}, index=pd.bdate_range("2024-01-02", periods=2))
    with pytest.raises(ValueError, match="No observed returns"):
        historical_scenario(returns, [1.0], "2008-01-01", "2008-12-31")
