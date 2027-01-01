"""Opt-in, networked integration checks for the real optional model libraries."""

from __future__ import annotations

import os
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quantscope.ml.explainability import explain_local, global_importance, waterfall_components
from quantscope.news.sentiment import FinBertSentiment

RUN = os.getenv("QUANTSCOPE_RUN_MODEL_INTEGRATION") == "1"
HAS_SHAP = find_spec("shap") is not None
HAS_FINBERT = find_spec("transformers") is not None and find_spec("torch") is not None


def _data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(914)
    x = pd.DataFrame(rng.normal(size=(180, 5)), columns=[f"f{i}" for i in range(5)])
    score = 1.2 * x.f0 - .7 * x.f1 + .4 * x.f2 + rng.normal(0, .5, len(x))
    y = (score > np.median(score)).astype(int)
    return x, y


@pytest.mark.skipif(not RUN or not HAS_SHAP, reason="set QUANTSCOPE_RUN_MODEL_INTEGRATION=1 and install the explainability extra")
def test_real_shap_local_global_and_waterfall_for_every_supported_model():
    x, y = _data()
    background, sample = x.iloc[:100], x.iloc[[150]]
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[:120], y[:120]),
        "Random Forest": RandomForestClassifier(n_estimators=24, min_samples_leaf=3,
            random_state=14).fit(x[:120], y[:120]),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=24, max_depth=2,
            random_state=14).fit(x[:120], y[:120]),
    }
    for name, model in models.items():
        local = explain_local(model, background, sample, model_name=name, prefer_shap=True)
        assert local.method == "SHAP", local.note
        assert local.additivity_error is not None and local.additivity_error < 1e-4
        assert np.isclose(local.base_value + local.contributions.sum(), local.model_output, atol=1e-4)
        assert local.output_units == ("log-odds" if name == "Logistic Regression" else "probability")
        components = waterfall_components(local, top_n=3)
        assert components.iloc[-1].feature == "Model output"
        assert np.isclose(components.iloc[:-1].value.sum(), local.model_output, atol=1e-4)
        global_values, method = global_importance(model, background, x.iloc[130:135],
            model_name=name, max_rows=5, prefer_shap=True)
        assert method == "SHAP"
        assert set(global_values.feature) == set(x.columns)
        assert np.isfinite(global_values.mean_absolute_contribution).all()


@pytest.mark.skipif(not RUN or not HAS_FINBERT, reason="set QUANTSCOPE_RUN_MODEL_INTEGRATION=1 and install the nlp extra")
def test_real_finbert_uses_cpu_batches_and_prosus_label_names():
    classifier = FinBertSentiment()
    results = classifier.predict_many([
        "The company reported record profits and strong revenue growth.",
        "The company warned of losses and sharply cut its earnings outlook.",
        "The company held its annual shareholder meeting on Tuesday.",
    ], batch_size=2)
    assert [result.label for result in results] == ["positive", "negative", "neutral"]
    assert all(result.method == "FinBERT:ProsusAI/finbert" for result in results)
    assert all(np.isclose(result.positive + result.negative + result.neutral, 1.0, atol=1e-5)
               for result in results)
