"""Chronological, purged ML evaluation for next-session direction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quantscope.analytics.indicators import technical_features


@dataclass(frozen=True)
class ChronologicalSplit:
    train: tuple[pd.DataFrame, pd.Series]
    validation: tuple[pd.DataFrame, pd.Series]
    test: tuple[pd.DataFrame, pd.Series]


def make_dataset(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features are known at close t; label is whether close t+1 > close t."""
    features = technical_features(bars)
    next_close = bars["Close"].shift(-1)
    target = (next_close > bars["Close"]).where(next_close.notna()).rename("up_next_session")
    features = features.replace([np.inf, -np.inf], np.nan)
    joined = features.join(target).dropna()
    # dropna also removes the final row whose next-session target is unknown.
    return joined.drop(columns="up_next_session"), joined["up_next_session"].astype("int8")


def chronological_split(
    features: pd.DataFrame, target: pd.Series, *, train_fraction: float = .60,
    validation_fraction: float = .20, horizon: int = 1,
) -> ChronologicalSplit:
    """Chronological 60/20/20 split with a horizon-sized gap at each boundary."""
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Train/validation fractions must be positive and sum to less than 1.")
    if horizon < 1:
        raise ValueError("horizon must be at least one row.")
    aligned_x, aligned_y = features.align(target, join="inner", axis=0)
    n = len(aligned_x)
    train_end, val_end = int(n * train_fraction), int(n * (train_fraction + validation_fraction))
    ranges = ((0, train_end - horizon), (train_end, val_end - horizon), (val_end, n))
    pieces = []
    for start, stop in ranges:
        if stop <= start:
            raise ValueError("Not enough observations for chronological split and purge gaps.")
        pieces.append((aligned_x.iloc[start:stop], aligned_y.iloc[start:stop]))
    return ChronologicalSplit(*pieces)


def _models(seed: int) -> dict[str, object]:
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed)),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=5,
            max_features="sqrt", class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=.04,
            max_depth=2, min_samples_leaf=8, random_state=seed),
    }


def _evaluate(y_true: pd.Series, probability: np.ndarray) -> dict[str, object]:
    predicted = (probability >= .5).astype(int)
    try:
        auc = float(roc_auc_score(y_true, probability)) if y_true.nunique() == 2 else float("nan")
    except ValueError:
        auc = float("nan")
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": auc, "confusion_matrix": matrix.tolist(),
    }


def _positive_probability(model: object, x: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(x)
    classes = list(model.classes_)
    return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(x))


def evaluate_models(
    features: pd.DataFrame, target: pd.Series, *, seed: int = 17,
) -> tuple[pd.DataFrame, dict[str, object], dict[str, object]]:
    """Fit on train, select by validation F1, then report one final test pass.

    The validation period is used for selection. The untouched final test period
    is not used for model or threshold choice. Preprocessing is inside the LR
    pipeline, so its scaler is fit only on each model's training rows.
    """
    if len(features) < 100 or len(target) < 100:
        raise ValueError("At least 100 labeled observations are required for model evaluation.")
    if target.nunique(dropna=True) < 2:
        raise ValueError("Model evaluation requires both direction classes in the history.")
    split = chronological_split(features, target)
    x_train, y_train = split.train
    x_val, y_val = split.validation
    x_test, y_test = split.test
    models = _models(seed)
    validation: dict[str, dict[str, object]] = {}
    test: dict[str, dict[str, object]] = {}
    validation_predictions: dict[str, dict[str, list[object]]] = {}
    test_predictions: dict[str, dict[str, list[object]]] = {}
    fitted: dict[str, object] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted[name] = model
        probability = _positive_probability(model, x_val)
        validation[name] = _evaluate(y_val, probability)
        validation_predictions[name] = {"dates": [str(value) for value in x_val.index],
                                        "probability": probability.tolist(), "actual": y_val.tolist()}
    majority = int(y_train.mean() >= .5)
    baseline_val_prob = np.full(len(y_val), float(majority))
    validation["Majority baseline"] = _evaluate(y_val, baseline_val_prob)
    chosen = max(models, key=lambda name: (validation[name]["f1"], validation[name]["roc_auc"] if np.isfinite(validation[name]["roc_auc"]) else -1))
    # Refit every candidate on development data, excluding the boundary label
    # that would otherwise use the first test-period close.
    full_x, full_y = features.align(target, join="inner", axis=0)
    n = len(full_x)
    val_end = int(n * .8)
    fit_end = val_end - 1
    development_x, development_y = full_x.iloc[:fit_end], full_y.iloc[:fit_end]
    for name in models:
        final_candidate = _models(seed)[name]
        final_candidate.fit(development_x, development_y)
        probability = _positive_probability(final_candidate, x_test)
        test[name] = _evaluate(y_test, probability)
        test_predictions[name] = {"dates": [str(value) for value in x_test.index],
                                  "probability": probability.tolist(), "actual": y_test.tolist()}
        fitted[name] = final_candidate
    final_model = fitted[chosen]
    test_majority = int(development_y.mean() >= .5)
    test["Majority baseline"] = _evaluate(y_test, np.full(len(y_test), float(test_majority)))
    rows = []
    for name in [*models, "Majority baseline"]:
        rows.append({"model": name, **{f"validation_{k}": v for k, v in validation[name].items() if k != "confusion_matrix"},
                     **{f"test_{k}": v for k, v in test[name].items() if k != "confusion_matrix"}})
    table = pd.DataFrame(rows).sort_values("validation_f1", ascending=False).reset_index(drop=True)
    report = {"selected_model_by_validation_f1": chosen, "validation": validation,
              "test": test, "validation_predictions": validation_predictions,
              "test_predictions": test_predictions,
              "split_sizes": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)}}
    return table, report, {"selected_model": final_model, "models": fitted, "split": split}


def walk_forward_validation(
    features: pd.DataFrame, target: pd.Series, *, folds: int = 5, model_name: str = "Logistic Regression",
    seed: int = 17,
) -> pd.DataFrame:
    """Expanding-window validation on development data, with one-row purges.

    The terminal 20% test set is excluded. Each validation block is predicted
    by a model fit on earlier rows only. Use the output to inspect stability,
    not to claim a future forecast.
    """
    if folds < 2:
        raise ValueError("At least two walk-forward folds are required.")
    x, y = features.align(target, join="inner", axis=0)
    test_start = int(len(x) * .8)
    development_x, development_y = x.iloc[:test_start], y.iloc[:test_start]
    boundaries = np.linspace(int(len(x) * .4), len(development_x), folds + 1, dtype=int)
    if model_name not in _models(seed):
        raise ValueError(f"Unknown model: {model_name}")
    records = []
    for fold in range(folds):
        train_end, val_end = boundaries[fold], boundaries[fold + 1]
        train_end -= 1
        if train_end < 30 or val_end <= boundaries[fold]:
            continue
        model = _models(seed)[model_name]
        model.fit(development_x.iloc[:train_end], development_y.iloc[:train_end])
        val_x = development_x.iloc[boundaries[fold]:val_end]
        val_y = development_y.iloc[boundaries[fold]:val_end]
        scores = _evaluate(val_y, _positive_probability(model, val_x))
        records.append({"fold": fold + 1, "train_rows": train_end, "validation_rows": len(val_y), **
                        {k: v for k, v in scores.items() if k != "confusion_matrix"}})
    return pd.DataFrame(records)


def feature_importance(model: object, feature_names: list[str]) -> pd.DataFrame:
    """Return tree impurity importance or absolute logistic coefficients."""
    estimator = model[-1] if hasattr(model, "steps") else model
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_).mean(axis=0)
    else:
        raise ValueError("Model does not expose feature importance or coefficients.")
    return pd.DataFrame({"feature": feature_names, "importance": values}).sort_values(
        "importance", ascending=False).reset_index(drop=True)


def latest_direction_probability(bars: pd.DataFrame, model_name: str, *, seed: int = 17) -> float:
    """Refit a validation-selected candidate on known labels and score latest close.

    This current estimate is not part of the historical holdout metrics. The
    latest feature row is known at the latest close, while all training labels
    end no later than that close.
    """
    candidates = _models(seed)
    if model_name not in candidates:
        raise ValueError(f"Unknown model: {model_name}")
    features, target = make_dataset(bars)
    latest = technical_features(bars).reindex(columns=features.columns).iloc[[-1]]
    if latest.empty or latest.isna().any(axis=None) or target.nunique() < 2:
        return float("nan")
    model = candidates[model_name]
    model.fit(features, target)
    return float(_positive_probability(model, latest)[0])
