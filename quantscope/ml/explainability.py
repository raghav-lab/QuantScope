"""Lazy model explanations with explicit SHAP and non-SHAP fallback labeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LocalExplanation:
    """A local attribution with output scale and additivity diagnostics."""

    model_name: str
    method: str
    base_value: float
    model_output: float
    output_units: str
    contributions: pd.Series
    additivity_error: float | None
    note: str


def _estimator(model: Any) -> Any:
    return model.steps[-1][1] if hasattr(model, "steps") else model


def _positive_probability(model: Any, frame: pd.DataFrame) -> float:
    probabilities = model.predict_proba(frame)[0]
    classes = list(model.classes_)
    return float(probabilities[classes.index(1)]) if 1 in classes else 0.0


def _positive_probabilities(model: Any, frame: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(frame)
    classes = list(model.classes_)
    return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(frame))


def _fallback_explanation(model: Any, background: pd.DataFrame, sample: pd.DataFrame,
                          model_name: str, note: str) -> LocalExplanation:
    estimator = _estimator(model)
    output_probability = _positive_probability(model, sample)
    if hasattr(estimator, "coef_"):
        scaler = model.named_steps.get("standardscaler") if hasattr(model, "named_steps") else None
        values = scaler.transform(sample) if scaler is not None else sample.to_numpy(dtype=float)
        coefficients = np.asarray(estimator.coef_[0], dtype=float)
        contributions = pd.Series(coefficients * values[0], index=sample.columns, dtype=float)
        base = float(np.asarray(estimator.intercept_).reshape(-1)[0])
        predicted_logit = float(np.asarray(estimator.decision_function(values)).reshape(-1)[0])
        return LocalExplanation(model_name, "Exact logistic coefficient decomposition", base,
            predicted_logit, "log-odds", contributions, abs(base + contributions.sum() - predicted_logit),
            f"SHAP unavailable or unsupported ({note}); these are exact linear log-odds contributions, not causal effects.")

    baseline = pd.DataFrame([background.median(axis=0)], columns=sample.columns)
    base_probability = _positive_probability(model, baseline)
    attribution = {}
    for feature in sample.columns:
        perturbed = baseline.copy()
        perturbed.loc[:, feature] = sample.iloc[0][feature]
        attribution[feature] = _positive_probability(model, perturbed) - base_probability
    return LocalExplanation(model_name, "One-feature perturbation fallback (not SHAP)", base_probability,
        output_probability, "probability", pd.Series(attribution, dtype=float), None,
        f"SHAP unavailable or unsupported ({note}); one-feature deltas are not additive and are not causal effects.")


def _shap_explanations(model: Any, background: pd.DataFrame, samples: pd.DataFrame,
                       model_name: str) -> list[LocalExplanation]:
    """Build one explainer and score a batch of rows on the correct output scale."""
    import shap

    estimator = _estimator(model)
    if len(background) > 100:
        positions = np.linspace(0, len(background) - 1, 100, dtype=int)
        background = background.iloc[positions]
    if hasattr(estimator, "coef_"):
        scaler = model.named_steps.get("standardscaler") if hasattr(model, "named_steps") else None
        background_values = scaler.transform(background) if scaler is not None else background
        sample_values = scaler.transform(samples) if scaler is not None else samples
        explainer = shap.LinearExplainer(estimator, background_values)
        raw_values = np.asarray(explainer.shap_values(sample_values), dtype=float)
        base_value = float(np.asarray(explainer.expected_value).reshape(-1)[-1])
        output_values = np.asarray(estimator.decision_function(sample_values), dtype=float).reshape(-1)
        output_units = "log-odds"
    elif hasattr(estimator, "feature_importances_"):
        explainer = shap.TreeExplainer(estimator, data=background,
            feature_perturbation="interventional", model_output="probability")
        raw_values = explainer.shap_values(samples)
        if isinstance(raw_values, list):
            raw_values = raw_values[-1]
        raw_values = np.asarray(raw_values, dtype=float)
        if raw_values.ndim == 3:
            raw_values = raw_values[:, :, -1]
        expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        base_value = float(expected[-1])
        output_values = _positive_probabilities(model, samples)
        output_units = "probability"
    else:
        raise ValueError("estimator has no supported coefficient or tree interface")
    if raw_values.shape != (len(samples), samples.shape[1]):
        raise ValueError(f"SHAP returned unexpected attribution shape {raw_values.shape}.")
    return [
        LocalExplanation(model_name, "SHAP", base_value, float(output), output_units,
            pd.Series(row, index=samples.columns, dtype=float),
            abs(base_value + float(row.sum()) - float(output)),
            "Background: up to 100 evenly spaced rows from training data. Attributions describe fitted-model behavior, not causal effects.")
        for row, output in zip(raw_values, output_values, strict=True)
    ]


def explain_local(
    model: Any,
    training_background: pd.DataFrame,
    sample: pd.DataFrame,
    *,
    model_name: str = "Selected model",
    prefer_shap: bool = True,
) -> LocalExplanation:
    """Explain one row using a training-only background and lazily loaded SHAP.

    Logistic Regression contributions are in log-odds, where linear additivity
    is checked against `decision_function`. Tree SHAP is requested on the
    positive-class probability scale. Unsupported estimators or absent SHAP
    receive a clearly labeled exact-logistic or perturbation fallback.
    """
    if training_background.empty or len(sample) != 1:
        raise ValueError("Use a nonempty training background and exactly one sample row.")
    if not training_background.columns.equals(sample.columns):
        raise ValueError("Sample and background features must have identical ordered columns.")
    if not np.isfinite(training_background.to_numpy(dtype=float)).all() or not np.isfinite(sample.to_numpy(dtype=float)).all():
        raise ValueError("Explanation inputs must be finite.")
    if not hasattr(model, "predict_proba"):
        raise ValueError("The estimator must expose predict_proba.")
    if not prefer_shap:
        return _fallback_explanation(model, training_background, sample, model_name, "disabled by caller")
    try:
        return _shap_explanations(model, training_background, sample, model_name)[0]
    except Exception as exc:
        return _fallback_explanation(model, training_background, sample, model_name,
                                     f"{type(exc).__name__}: {exc}")


def global_importance(
    model: Any,
    training_background: pd.DataFrame,
    evaluation_rows: pd.DataFrame,
    *,
    model_name: str = "Selected model",
    max_rows: int = 100,
    prefer_shap: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Average absolute local contributions; SHAP is preferred and lazy-loaded."""
    if max_rows < 1 or evaluation_rows.empty:
        raise ValueError("At least one evaluation row and positive max_rows are required.")
    if not training_background.columns.equals(evaluation_rows.columns):
        raise ValueError("Evaluation and training feature columns must match in order.")
    sample = evaluation_rows.iloc[:max_rows]
    if prefer_shap:
        try:
            explanations = _shap_explanations(model, training_background, sample, model_name)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            explanations = [_fallback_explanation(model, training_background, sample.iloc[[position]],
                model_name, reason) for position in range(len(sample))]
    else:
        explanations = [_fallback_explanation(model, training_background, sample.iloc[[position]],
            model_name, "disabled by caller") for position in range(len(sample))]
    values = np.vstack([explanation.contributions.to_numpy(dtype=float) for explanation in explanations])
    result = pd.DataFrame({"feature": sample.columns,
        "mean_absolute_contribution": np.abs(values).mean(axis=0)})
    return result.sort_values("mean_absolute_contribution", ascending=False).reset_index(drop=True), explanations[0].method


def plain_english_explanation(explanation: LocalExplanation, *, limit: int = 5) -> list[str]:
    """Render factual descriptions of calculated contributions without causal claims."""
    if limit < 1:
        raise ValueError("limit must be positive.")
    lines = []
    for feature, value in explanation.contributions.reindex(
        explanation.contributions.abs().sort_values(ascending=False).index
    ).head(limit).items():
        direction = "raised" if value > 0 else "lowered" if value < 0 else "did not change"
        lines.append(f"{feature} {direction} the model score by {abs(float(value)):.4g} {explanation.output_units}.")
    return lines


def waterfall_components(explanation: LocalExplanation, *, top_n: int = 12) -> pd.DataFrame:
    """Build a truthful additive waterfall, aggregating hidden features.

    Nonadditive perturbation explanations have no mathematically valid
    waterfall and are rejected. Any numerical difference between the
    attribution sum and model output is shown as an explicit residual step.
    """
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    if explanation.additivity_error is None:
        raise ValueError("A waterfall requires additive feature contributions.")
    ordered = explanation.contributions.reindex(
        explanation.contributions.abs().sort_values(ascending=False).index)
    visible = ordered.iloc[:top_n]
    hidden = ordered.iloc[top_n:]
    rows = [{"feature": "Base value", "measure": "absolute", "value": float(explanation.base_value)}]
    rows.extend({"feature": str(feature), "measure": "relative", "value": float(value)}
                for feature, value in visible.items())
    if not hidden.empty:
        rows.append({"feature": "Other features", "measure": "relative", "value": float(hidden.sum())})
    residual = float(explanation.model_output - explanation.base_value - explanation.contributions.sum())
    if abs(residual) > 1e-12:
        rows.append({"feature": "Additivity residual", "measure": "relative", "value": residual})
    rows.append({"feature": "Model output", "measure": "total", "value": float(explanation.model_output)})
    return pd.DataFrame(rows)
