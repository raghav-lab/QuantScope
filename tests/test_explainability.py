import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from quantscope.ml.explainability import (LocalExplanation, explain_local, global_importance,
    plain_english_explanation, waterfall_components)


def data():
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(rng.normal(size=(100, 3)), columns=["rsi", "macd", "volatility"])
    target = ((frame.rsi * .8 + frame.macd * .4) > 0).astype(int)
    return frame, target


def test_logistic_fallback_is_additive_in_log_odds_and_uses_training_rows():
    frame, target = data()
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(frame.iloc[:70], target.iloc[:70])
    result = explain_local(model, frame.iloc[:70], frame.iloc[[75]], prefer_shap=False)
    assert result.output_units == "log-odds"
    assert result.method.startswith("Exact logistic")
    assert result.additivity_error is not None and result.additivity_error < 1e-10
    assert np.isclose(result.base_value + result.contributions.sum(), result.model_output)
    text = plain_english_explanation(result)
    assert len(text) == 3 and all("causal" not in line.lower() for line in text)


def test_tree_fallback_is_explicitly_non_shap_and_global_importance_is_labelled():
    frame, target = data()
    model = DecisionTreeClassifier(max_depth=3, random_state=1).fit(frame.iloc[:70], target.iloc[:70])
    local = explain_local(model, frame.iloc[:70], frame.iloc[[75]], prefer_shap=False)
    assert "not SHAP" in local.method
    assert local.additivity_error is None
    global_result, method = global_importance(model, frame.iloc[:70], frame.iloc[70:], max_rows=5,
                                              prefer_shap=False)
    assert len(global_result) == 3
    assert method == "One-feature perturbation fallback (not SHAP)"


def test_additive_waterfall_accounts_for_hidden_features_and_rejects_nonadditive_fallback():
    explanation = LocalExplanation("fixture", "SHAP", .2, .9, "probability",
        pd.Series({"rsi": .5, "macd": .1, "volume": .1}), 0.0, "fixture")
    rows = waterfall_components(explanation, top_n=1)
    assert rows.feature.tolist() == ["Base value", "rsi", "Other features", "Model output"]
    assert np.isclose(rows.value.iloc[0] + rows.value.iloc[1] + rows.value.iloc[2], .9)
    assert rows.measure.tolist() == ["absolute", "relative", "relative", "total"]
    nonadditive = LocalExplanation("fixture", "perturbation", .5, .7, "probability",
        pd.Series({"rsi": .2}), None, "not additive")
    try:
        waterfall_components(nonadditive)
    except ValueError as exc:
        assert "additive" in str(exc)
    else:
        raise AssertionError("nonadditive explanation should not produce a waterfall")


def test_explainability_rejects_mismatched_and_nonfinite_inputs():
    frame, target = data()
    model = LogisticRegression().fit(frame.iloc[:70], target.iloc[:70])
    wrong = frame.iloc[[75]].rename(columns={"rsi": "other"})
    try:
        explain_local(model, frame.iloc[:70], wrong, prefer_shap=False)
    except ValueError as exc:
        assert "identical ordered columns" in str(exc)
    else:
        raise AssertionError("mismatched explanation features should fail")
    invalid = frame.iloc[[75]].copy()
    invalid.iloc[0, 0] = np.inf
    try:
        explain_local(model, frame.iloc[:70], invalid, prefer_shap=False)
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("nonfinite explanation inputs should fail")
