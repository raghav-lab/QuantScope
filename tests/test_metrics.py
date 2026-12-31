import numpy as np
import pandas as pd

from quantscope.analytics.metrics import beta, max_drawdown, performance_metrics


def test_hand_calculated_return_metrics():
    returns = pd.Series([.10, -.10, .10, -.10])
    result = performance_metrics(returns, periods_per_year=4)
    wealth = 1.1 * .9 * 1.1 * .9
    assert np.isclose(result["total_return"], wealth - 1)
    assert np.isclose(result["cagr"], wealth ** (4 / 4) - 1)
    assert np.isclose(result["historical_var"], .10)
    assert np.isclose(result["historical_cvar"], .10)
    assert np.isclose(max_drawdown(pd.Series([.10, -.20])), -0.20)


def test_sharpe_sortino_and_zero_denominator():
    constant = performance_metrics(pd.Series([.01] * 20))
    assert np.isnan(constant["sharpe"])
    assert np.isnan(constant["sortino"])
    varied = performance_metrics(pd.Series([-.02, .01, .03, -.01]))
    assert np.isfinite(varied["sharpe"])
    assert np.isfinite(varied["sortino"])


def test_beta_alignment_and_constant_benchmark():
    market = pd.Series([-.02, 0, .02, .04])
    asset = 2 * market + .001
    assert np.isclose(beta(asset, market), 2)
    assert np.isnan(beta(asset, pd.Series([1, 1, 1, 1])))


def test_empty_and_invalid_confidence():
    assert performance_metrics(pd.Series(dtype=float))["observations"] == 0
    try:
        performance_metrics(pd.Series([.1]), confidence=1)
    except ValueError as exc:
        assert "confidence" in str(exc)
    else:
        raise AssertionError("invalid confidence should fail")
    full_loss = performance_metrics(pd.Series([-1.0]))
    assert full_loss["cagr"] == -1.0
