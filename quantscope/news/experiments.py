"""Leakage-aware technical-only, sentiment-only, and fused model comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_news_feature_sets(
    technical: pd.DataFrame,
    sentiment: pd.DataFrame,
    target: pd.Series,
    *,
    seed: int = 17,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare fixed logistic baselines with purged chronological evaluation.

    This function requires real, timestamp-aligned sentiment features from the
    caller. It never creates headlines or sentiment data. Model selection and
    threshold fitting are not performed; the terminal test block is evaluated
    once after a train+validation refit that purges its boundary label.
    """
    y = target.dropna().copy()
    x_technical, y = technical.align(y, join="inner", axis=0)
    x_sentiment, _ = sentiment.align(target, join="inner", axis=0)
    common = x_technical.index.intersection(x_sentiment.index).intersection(y.index).sort_values()
    x_technical, x_sentiment, y = x_technical.loc[common], x_sentiment.loc[common], y.loc[common]
    if len(common) < 100 or y.nunique() < 2:
        raise ValueError("At least 100 aligned rows and both target classes are required.")
    for frame, label in ((x_technical, "technical"), (x_sentiment, "sentiment")):
        if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"{label} features must be nonempty and finite.")
    if not y.isin([0, 1]).all():
        raise ValueError("Target must contain binary 0/1 labels.")
    n = len(y)
    train_end, validation_end = int(n * .60), int(n * .80)
    fit_end = validation_end - 1  # target at t uses close t+1
    if train_end < 30 or fit_end <= train_end or validation_end >= n:
        raise ValueError("Not enough rows for purged train/validation/test blocks.")
    feature_sets = {
        "A · Technical only": x_technical,
        "B · Sentiment only": x_sentiment,
        "C · Technical + sentiment": x_technical.join(x_sentiment, how="inner", rsuffix="_news"),
    }
    majority = int(y.iloc[:train_end - 1].mean() >= .5)
    rows = []
    details: dict[str, object] = {"split_sizes": {"train": train_end - 1,
        "validation": validation_end - train_end - 1, "test": n - validation_end},
        "feature_sets": {}}
    for name, features in feature_sets.items():
        features = features.loc[common]
        model = make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed))
        model.fit(features.iloc[:train_end - 1], y.iloc[:train_end - 1])
        validation_prob = _positive_probability(model, features.iloc[train_end:validation_end - 1])
        validation_y = y.iloc[train_end:validation_end - 1]
        final = make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed))
        final.fit(features.iloc[:fit_end], y.iloc[:fit_end])
        test_prob = _positive_probability(final, features.iloc[validation_end:])
        test_y = y.iloc[validation_end:]
        validation_metrics = _metrics(validation_y, validation_prob)
        test_metrics = _metrics(test_y, test_prob)
        rows.append({"model": name, **{f"validation_{key}": value for key, value in validation_metrics.items()},
                     **{f"test_{key}": value for key, value in test_metrics.items()}})
        details["feature_sets"][name] = {"model": final, "validation_probability": validation_prob,
            "validation_target": validation_y, "test_probability": test_prob, "test_target": test_y}
    baseline_val = np.full(validation_end - train_end - 1, float(majority))
    baseline_test = np.full(n - validation_end, float(majority))
    rows.append({"model": "Majority baseline", **{f"validation_{key}": value
        for key, value in _metrics(y.iloc[train_end:validation_end - 1], baseline_val).items()},
        **{f"test_{key}": value for key, value in _metrics(y.iloc[validation_end:], baseline_test).items()}})
    details["majority_class"] = majority
    return pd.DataFrame(rows), details


def _positive_probability(model: object, features: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(features))


def _metrics(target: pd.Series, probability: np.ndarray) -> dict[str, float]:
    predicted = (probability >= .5).astype(int)
    return {"accuracy": float(accuracy_score(target, predicted)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
        "f1": float(f1_score(target, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probability)) if target.nunique() == 2 else float("nan"),
        "brier_score": float(brier_score_loss(target, probability))}
