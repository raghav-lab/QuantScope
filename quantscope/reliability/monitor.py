"""Point-in-time model reliability and feature-distribution diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score


@dataclass(frozen=True)
class RegimeThresholds:
    """Training-only volatility cutoffs used by the transparent regime rule."""

    low_volatility: float
    high_volatility: float


def _finite(values: pd.Series | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def population_stability_index(reference: pd.Series, current: pd.Series, *, bins: int = 10) -> float:
    """Calculate PSI using quantile bins fit on reference observations only.

    `sum((current_share-reference_share) * ln(current_share/reference_share))`
    is symmetric only in neither argument nor interpretation. A high value is
    a feature-distribution change signal, not proof of concept drift.
    """
    if bins < 2:
        raise ValueError("PSI needs at least two bins.")
    ref, cur = _finite(reference), _finite(current)
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("PSI needs at least two finite values in each sample.")
    quantiles = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    internal = np.unique(quantiles)
    edges = np.concatenate(([-np.inf], internal, [np.inf]))
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    epsilon = 1e-6
    ref_share = (ref_counts + epsilon) / (ref_counts.sum() + epsilon * len(ref_counts))
    cur_share = (cur_counts + epsilon) / (cur_counts.sum() + epsilon * len(cur_counts))
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_drift(reference: pd.Series, current: pd.Series) -> dict[str, float]:
    """Two-sample KS statistic and p-value for a continuous feature."""
    ref, cur = _finite(reference), _finite(current)
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("KS drift needs at least two finite values in each sample.")
    result = ks_2samp(ref, cur, alternative="two-sided", method="auto")
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    psi_threshold: float | None = None,
    ks_alpha: float | None = None,
) -> pd.DataFrame:
    """Compare matching columns and preserve missingness as a data-quality signal."""
    if reference.empty or current.empty:
        raise ValueError("Reference and current feature frames must be nonempty.")
    if not 0 < (ks_alpha if ks_alpha is not None else 0.05) < 1:
        raise ValueError("ks_alpha must be between 0 and 1.")
    rows = []
    for feature in reference.columns.intersection(current.columns):
        ref, cur = reference[feature], current[feature]
        quality = float(cur.notna().mean())
        ref_values, cur_values = _finite(ref), _finite(cur)
        if len(ref_values) < 2 or len(cur_values) < 2:
            rows.append({"feature": feature, "psi": np.nan, "ks_statistic": np.nan,
                         "ks_p_value": np.nan, "current_missing_fraction": 1 - quality,
                         "psi_drift": False, "ks_drift": False, "insufficient_data": True})
            continue
        psi = population_stability_index(ref, cur)
        ks = ks_drift(ref, cur)
        rows.append({"feature": feature, "psi": psi, "ks_statistic": ks["statistic"],
                     "ks_p_value": ks["p_value"], "current_missing_fraction": 1 - quality,
                     "psi_drift": bool(psi_threshold is not None and psi > psi_threshold),
                     "ks_drift": bool(ks_alpha is not None and ks["p_value"] < ks_alpha),
                     "insufficient_data": False})
    return pd.DataFrame(rows)


def fit_regime_thresholds(training_volatility: pd.Series) -> RegimeThresholds:
    """Fit low/high volatility cutoffs using the historical training sample."""
    values = _finite(training_volatility)
    if len(values) < 20:
        raise ValueError("At least 20 training volatility observations are required.")
    return RegimeThresholds(float(np.quantile(values, .25)), float(np.quantile(values, .75)))


def classify_market_regime(close: pd.Series, thresholds: RegimeThresholds, *, window: int = 20,
                           trend_window: int = 50) -> pd.Series:
    """Label each date from trailing trend and training-fitted volatility cutoffs.

    High/low volatility takes precedence. Otherwise trend requires agreement
    between trailing `window` return and the `trend_window` SMA; disagreement is
    classified as sideways. No future observations are read.
    """
    if window < 2 or trend_window < 2:
        raise ValueError("Regime windows must be at least two sessions.")
    returns = close.pct_change()
    realized_vol = returns.rolling(window).std(ddof=1) * np.sqrt(252)
    trailing_return = close.pct_change(window)
    trend_mean = close.rolling(trend_window).mean()
    regimes = pd.Series("Insufficient history", index=close.index, dtype="object")
    valid = realized_vol.notna() & trailing_return.notna() & trend_mean.notna()
    regimes.loc[valid] = "Sideways market"
    regimes.loc[valid & (realized_vol > thresholds.high_volatility)] = "High-volatility regime"
    regimes.loc[valid & (realized_vol < thresholds.low_volatility)] = "Low-volatility regime"
    normal = valid & (realized_vol >= thresholds.low_volatility) & (realized_vol <= thresholds.high_volatility)
    regimes.loc[normal & (close > trend_mean) & (trailing_return > 0)] = "Bullish trend"
    regimes.loc[normal & (close < trend_mean) & (trailing_return < 0)] = "Bearish trend"
    return regimes.rename("market_regime")


def prediction_uncertainty(probability: float) -> float:
    """Return normalized Bernoulli entropy in nats, with 0 confident and ln(2) unsure."""
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability must be finite and between zero and one.")
    terms = [p * np.log(p) for p in (probability, 1 - probability) if p > 0]
    return float(-sum(terms))


def model_disagreement(probabilities: pd.DataFrame) -> pd.Series:
    """Cross-model standard deviation for each timestamp, without choosing a winner."""
    if probabilities.shape[1] < 2:
        raise ValueError("Disagreement needs probability columns from at least two models.")
    return probabilities.std(axis=1, ddof=1).rename("model_disagreement")


def select_abstention_threshold(probability: pd.Series, target: pd.Series) -> dict[str, float]:
    """Choose a confidence cutoff on validation rows by F1, tie-breaking on coverage.

    Candidates are the observed validation confidence margins, so the cutoff is
    derived from validation behavior rather than a hand-set confidence percent.
    Final test data must only be passed to `selective_metrics` after fitting.
    """
    aligned = pd.concat([probability.rename("p"), target.rename("y")], axis=1).dropna()
    if len(aligned) < 30 or aligned["y"].nunique() < 2:
        raise ValueError("Threshold selection requires 30 validation rows and both classes.")
    if ((aligned["p"] < 0) | (aligned["p"] > 1)).any():
        raise ValueError("Probabilities must be between zero and one.")
    confidence = (aligned["p"] - .5).abs() * 2
    predicted = (aligned["p"] >= .5).astype(int)
    candidates = np.unique(np.concatenate(([0.0], confidence.to_numpy())))
    evaluations = []
    for threshold in candidates:
        accepted = confidence >= threshold
        if not accepted.any():
            continue
        score = f1_score(aligned.loc[accepted, "y"], predicted.loc[accepted], zero_division=0)
        evaluations.append((float(score), float(accepted.mean()), float(threshold)))
    score, coverage, threshold = max(evaluations, key=lambda row: (row[0], row[1], -row[2]))
    return {"confidence_threshold": threshold, "validation_f1": score, "validation_coverage": coverage}


def rolling_drift_scores(reference: pd.DataFrame, validation: pd.DataFrame, *, window: int = 20) -> pd.Series:
    """Return max feature PSI at each validation date using trailing rows only."""
    if window < 2 or reference.empty or validation.empty:
        raise ValueError("Drift scoring needs nonempty frames and window >= 2.")
    common = reference.columns.intersection(validation.columns)
    if common.empty:
        raise ValueError("Reference and validation data have no common features.")
    scores = pd.Series(np.nan, index=validation.index, name="max_psi", dtype=float)
    for end in range(window - 1, len(validation)):
        current = validation.iloc[end - window + 1:end + 1]
        values = [population_stability_index(reference[name], current[name]) for name in common]
        scores.iloc[end] = max(values)
    return scores


def select_drift_threshold(score: pd.Series, error: pd.Series) -> dict[str, float]:
    """Fit a drift warning threshold by validation F1 against observed errors.

    Each score must be computed causally from a trailing validation window and
    the error label must be known by that row's validation outcome date.
    """
    aligned = pd.concat([score.rename("score"), error.rename("error")], axis=1).dropna()
    if len(aligned) < 30 or aligned["error"].nunique() < 2:
        raise ValueError("Drift threshold fitting requires 30 rows and both correct and incorrect outcomes.")
    candidates = np.unique(np.r_[aligned["score"].to_numpy(), np.inf])
    results = []
    for threshold in candidates:
        detected = aligned["score"] >= threshold
        f1 = f1_score(aligned["error"].astype(int), detected.astype(int), zero_division=0)
        precision = float(((aligned["error"].astype(bool)) & detected).sum() / max(int(detected.sum()), 1))
        results.append((float(f1), precision, float(-threshold), float(threshold)))
    f1, precision, _, threshold = max(results)
    return {"psi_threshold": threshold, "validation_error_detection_f1": f1,
            "validation_error_detection_precision": precision}


def selective_metrics(probability: pd.Series, target: pd.Series, threshold: float) -> dict[str, float | int]:
    """Score predictions above a validation-selected confidence threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one.")
    aligned = pd.concat([probability.rename("p"), target.rename("y")], axis=1).dropna()
    if aligned.empty:
        raise ValueError("At least one probability/outcome pair is required.")
    predicted = (aligned["p"] >= .5).astype(int)
    accepted = (aligned["p"] - .5).abs() * 2 >= threshold
    kept_y, kept_pred, kept_prob = aligned.loc[accepted, "y"], predicted.loc[accepted], aligned.loc[accepted, "p"]
    return {"coverage": float(accepted.mean()), "accepted_rows": int(accepted.sum()),
            "accuracy": float(accuracy_score(kept_y, kept_pred)) if len(kept_y) else np.nan,
            "selective_risk": float(1 - accuracy_score(kept_y, kept_pred)) if len(kept_y) else np.nan,
            "f1": float(f1_score(kept_y, kept_pred, zero_division=0)) if len(kept_y) else np.nan,
            "brier_score": float(brier_score_loss(kept_y, kept_prob)) if len(kept_y) else np.nan}


def calibration_table(probability: pd.Series, target: pd.Series, *, bins: int = 10) -> pd.DataFrame:
    """Observed positive rate and mean probability for equal-width score bins."""
    if bins < 2:
        raise ValueError("At least two calibration bins are required.")
    aligned = pd.concat([probability.rename("p"), target.rename("y")], axis=1).dropna()
    aligned = aligned[(aligned["p"] >= 0) & (aligned["p"] <= 1)]
    if aligned.empty:
        return pd.DataFrame(columns=["bin", "count", "mean_probability", "observed_rate"])
    edges = np.linspace(0, 1, bins + 1)
    aligned["bin"] = pd.cut(aligned["p"], bins=edges, include_lowest=True, duplicates="drop")
    return (aligned.groupby("bin", observed=True).agg(count=("y", "size"),
            mean_probability=("p", "mean"), observed_rate=("y", "mean")).reset_index())


def rolling_prediction_metrics(
    predictions: pd.DataFrame,
    *,
    as_of: str | pd.Timestamp,
    window: int = 60,
) -> pd.DataFrame:
    """Evaluate only matured rows whose `outcome_date` is at/before the clock."""
    required = {"prediction_date", "outcome_date", "probability", "actual"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Predictions must include {', '.join(sorted(required))}.")
    if window < 2:
        raise ValueError("window must be at least two.")
    data = predictions.copy()
    data["prediction_date"] = pd.to_datetime(data["prediction_date"])
    data["outcome_date"] = pd.to_datetime(data["outcome_date"])
    clock = pd.Timestamp(as_of).normalize()
    if clock.tzinfo is not None:
        clock = clock.tz_convert("Asia/Kolkata").tz_localize(None).normalize()
    data = data.loc[data["outcome_date"] <= clock].sort_values("outcome_date").tail(window)
    if data.empty:
        return pd.DataFrame(columns=["outcome_date", "rows", "accuracy", "f1", "brier_score"])
    rows = []
    for end in range(1, len(data) + 1):
        window_rows = data.iloc[max(0, end - window):end]
        pred = (window_rows["probability"] >= .5).astype(int)
        rows.append({"outcome_date": window_rows["outcome_date"].iloc[-1], "rows": len(window_rows),
            "accuracy": accuracy_score(window_rows["actual"], pred),
            "f1": f1_score(window_rows["actual"], pred, zero_division=0),
            "brier_score": brier_score_loss(window_rows["actual"], window_rows["probability"])})
    return pd.DataFrame(rows)


def reliability_state(*, training_rows: int, min_training_rows: int, probability: float,
                      threshold: float, drifted_features: int, missing_fraction: float) -> str:
    """Map diagnostics to available/caution/withheld/insufficient states."""
    if training_rows < min_training_rows:
        return "Insufficient historical data"
    if not np.isfinite(probability) or not np.isfinite(threshold) or missing_fraction > 0:
        return "Prediction withheld"
    confidence = abs(probability - .5) * 2
    if confidence < threshold:
        return "Prediction withheld"
    if drifted_features:
        return "Use caution"
    return "Prediction available"


def compare_reliability_strategies(
    bars: pd.DataFrame,
    prediction_dates: pd.DatetimeIndex | pd.Series,
    probability: np.ndarray | pd.Series,
    *,
    confidence_threshold: float,
    training_majority: int,
    drift_scores: pd.Series | None = None,
    psi_threshold: float | None = None,
    transaction_cost_bps: float = 10,
    slippage_bps: float = 5,
) -> pd.DataFrame:
    """Compare price-only ML, abstention, drift-aware, baseline, and buy/hold.

    Signals are formed at each test close and passed to the existing backtester,
    which fills them at the next available open. This comparison is limited to
    the supplied prediction dates; it must be called only after the validation
    thresholds have already been fitted.
    """
    from quantscope.backtesting.engine import run_backtest
    from quantscope.backtesting.strategies import buy_and_hold

    dates = pd.DatetimeIndex(pd.to_datetime(prediction_dates))
    scores = np.asarray(probability, dtype=float).reshape(-1)
    if len(dates) != len(scores) or len(dates) < 3 or not np.isfinite(scores).all():
        raise ValueError("At least three finite probability/date pairs are required.")
    if not 0 <= confidence_threshold <= 1 or training_majority not in {0, 1}:
        raise ValueError("Invalid validation threshold or majority baseline class.")
    window = bars.loc[bars.index >= dates.min()].copy()
    if len(window) < 4:
        raise ValueError("The test replay window needs at least four price sessions.")
    dates = dates.intersection(window.index, sort=False)
    score_series = pd.Series(scores, index=pd.DatetimeIndex(pd.to_datetime(prediction_dates))).reindex(dates)
    standard = (score_series >= .5).astype(float)
    confidence = (score_series - .5).abs() * 2
    abstention = standard.where(confidence >= confidence_threshold, 0.0)
    monitored = abstention.copy()
    if drift_scores is not None and psi_threshold is not None:
        current_drift = drift_scores.reindex(dates)
        monitored = monitored.where(current_drift <= psi_threshold, 0.0)
    strategies = {"Standard ML": standard, "Reliability-aware ML": monitored,
                  "ML with abstention": abstention,
                  "Majority baseline": pd.Series(float(training_majority), index=dates),
                  "Buy and hold": pd.Series(1.0, index=dates)}
    rows = []
    for name, values in strategies.items():
        signal = pd.Series(0.0, index=window.index, name="signal")
        signal.loc[values.index] = values.to_numpy(dtype=float)
        result = run_backtest(window, signal, transaction_cost_bps=transaction_cost_bps,
                              slippage_bps=slippage_bps)
        rows.append({"strategy": name, "prediction_coverage": float(values.ne(0).mean()),
            "total_return": float(result.metrics["total_return"]),
            "annualized_volatility": float(result.metrics["annualized_volatility"]),
            "sharpe": float(result.metrics["sharpe"]), "max_drawdown": float(result.metrics["max_drawdown"]),
            "transaction_cost_fraction": float(result.metrics["total_cost_fraction"])})
    return pd.DataFrame(rows)
