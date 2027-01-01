import numpy as np
import pandas as pd
import pytest

from quantscope.reliability.monitor import (
    calibration_table,
    compare_reliability_strategies,
    classify_market_regime,
    feature_drift,
    fit_regime_thresholds,
    ks_drift,
    model_disagreement,
    population_stability_index,
    prediction_uncertainty,
    reliability_state,
    rolling_prediction_metrics,
    rolling_drift_scores,
    select_drift_threshold,
    select_abstention_threshold,
    selective_metrics,
)


def test_psi_and_ks_detect_distribution_shift_without_claiming_concept_drift():
    rng = np.random.default_rng(12)
    reference = pd.Series(rng.normal(0, 1, 1000))
    same = pd.Series(rng.normal(0, 1, 1000))
    shifted = pd.Series(rng.normal(2, 1, 1000))
    assert population_stability_index(reference, same) < population_stability_index(reference, shifted)
    assert ks_drift(reference, shifted)["p_value"] < .05
    report = feature_drift(pd.DataFrame({"x": reference}), pd.DataFrame({"x": shifted}),
                           psi_threshold=.2, ks_alpha=.05)
    assert report.loc[0, "psi_drift"] and report.loc[0, "ks_drift"]
    assert not bool(report.loc[0, "insufficient_data"])


def test_drift_rejects_tiny_samples_and_reports_missing_data():
    with pytest.raises(ValueError, match="at least two"):
        population_stability_index(pd.Series([1]), pd.Series([1]))
    result = feature_drift(pd.DataFrame({"x": [1, 2, 3]}), pd.DataFrame({"x": [np.nan, 2, 3]}))
    assert np.isclose(result.loc[0, "current_missing_fraction"], 1 / 3)


def test_validation_selected_abstention_and_selective_metrics():
    idx = pd.RangeIndex(40)
    target = pd.Series(([0, 1] * 20), index=idx)
    probability = pd.Series([.51 if y == 0 else .49 for y in target], index=idx)
    probability.iloc[:20] = [.05 if y == 0 else .95 for y in target.iloc[:20]]
    selected = select_abstention_threshold(probability, target)
    assert 0 <= selected["confidence_threshold"] <= 1
    evaluated = selective_metrics(probability, target, selected["confidence_threshold"])
    assert 0 < evaluated["coverage"] <= 1
    assert evaluated["accepted_rows"] >= 1
    with pytest.raises(ValueError, match="30 validation"):
        select_abstention_threshold(probability.iloc[:10], target.iloc[:10])


def test_drift_warning_threshold_is_fit_only_from_validation_error_labels():
    rng = np.random.default_rng(10)
    reference = pd.DataFrame({"x": rng.normal(0, 1, 200)})
    index = pd.bdate_range("2024-01-02", periods=80)
    validation = pd.DataFrame({"x": np.r_[rng.normal(0, 1, 40), rng.normal(2, 1, 40)]}, index=index)
    scores = rolling_drift_scores(reference, validation, window=10)
    errors = pd.Series((scores > scores.quantile(.6)).astype(int), index=index)
    fitted = select_drift_threshold(scores, errors)
    assert fitted["psi_threshold"] > 0
    assert fitted["validation_error_detection_f1"] > 0


def test_matured_outcomes_only_calibration_uncertainty_and_disagreement():
    predictions = pd.DataFrame({
        "prediction_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        "outcome_date": pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"]),
        "probability": [.9, .3, .7], "actual": [1, 0, 1],
    })
    metrics = rolling_prediction_metrics(predictions, as_of="2024-01-04", window=2)
    assert metrics.outcome_date.max() == pd.Timestamp("2024-01-04")
    assert len(metrics) == 2
    table = calibration_table(predictions.probability, predictions.actual, bins=3)
    assert table["count"].sum() == 3
    assert prediction_uncertainty(.5) > prediction_uncertainty(.99)
    disagreement = model_disagreement(pd.DataFrame({"a": [.1, .9], "b": [.9, .1]}))
    assert (disagreement > 0).all()


def test_regime_thresholds_are_fitted_from_training_and_apply_trailing_rules():
    rng = np.random.default_rng(8)
    training = pd.Series(rng.uniform(.1, .4, 200))
    thresholds = fit_regime_thresholds(training)
    close = pd.Series(np.linspace(100, 150, 100), index=pd.bdate_range("2024-01-02", periods=100))
    regime = classify_market_regime(close, thresholds)
    assert regime.iloc[:49].eq("Insufficient history").all()
    assert regime.iloc[-1] in {"Bullish trend", "High-volatility regime", "Low-volatility regime"}
    assert reliability_state(training_rows=10, min_training_rows=20, probability=.9,
                             threshold=.2, drifted_features=0, missing_fraction=0) == "Insufficient historical data"
    assert reliability_state(training_rows=100, min_training_rows=20, probability=.51,
                             threshold=.2, drifted_features=0, missing_fraction=0) == "Prediction withheld"


def test_reliability_strategy_comparison_uses_next_open_backtest_and_reports_risk():
    index = pd.bdate_range("2024-01-02", periods=8)
    close = np.array([100, 101, 99, 102, 105, 103, 108, 107], dtype=float)
    bars = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * .99,
                         "Close": close, "Volume": 1000}, index=index)
    dates = index[2:7]
    probability = pd.Series([.8, .6, .4, .2, .9], index=dates)
    result = compare_reliability_strategies(bars, dates, probability, confidence_threshold=.3,
        training_majority=1, drift_scores=pd.Series(0.0, index=dates), psi_threshold=.2)
    assert set(result.strategy) == {"Standard ML", "Reliability-aware ML", "ML with abstention",
                                    "Majority baseline", "Buy and hold"}
    assert result["prediction_coverage"].between(0, 1).all()
    assert result["transaction_cost_fraction"].ge(0).all()
