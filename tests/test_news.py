from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from quantscope.news.experiments import evaluate_news_feature_sets
from quantscope.news.sentiment import (
    FinBertSentiment,
    LexiconSentiment,
    aggregate_daily_sentiment,
    align_news_to_sessions,
    analyze_headlines,
    event_impact,
    import_news_csv,
    link_ticker_by_company_name,
    sentiment_features_for_ticker,
)


def test_csv_ingestion_normalizes_timezone_provenance_and_deduplicates():
    content = (b"headline,published_at,ticker,source,source_url\n"
        b"Reliance reports record profit,2024-01-02 09:15:00+05:30,RELIANCE.NS,Wire,https://example.com/a\n"
        b"Reliance reports record profit,2024-01-02 03:45:00+00:00,RELIANCE.NS,Wire,https://example.com/a\n"
        b"<b>Infosys beats earnings</b>,2024-01-03 10:00:00,INFY.NS,Source,\n")
    news = import_news_csv(content)
    assert len(news) == 2
    assert str(news.published_at.dt.tz) == "Asia/Kolkata"
    assert news.iloc[0].published_at.hour == 9
    assert news.iloc[1].headline == "Infosys beats earnings"
    assert news.iloc[0].source == "Wire"
    assert news.iloc[0].source_url == "https://example.com/a"
    with pytest.raises(ValueError, match="missing required"):
        import_news_csv(b"headline,published_at\nmissing fields,2024-01-01\n")


def test_headline_preprocessing_company_linking_and_optional_finbert_injection():
    assert link_ticker_by_company_name("Reliance Industries reports a record profit", ["RELIANCE.NS"]) == ["RELIANCE.NS"]
    lexicon = LexiconSentiment()
    positive = lexicon.predict("Company reports strong profit growth")
    neutral = lexicon.predict("The company held an investor meeting")
    assert positive.label == "positive" and positive.score == 1
    assert neutral.label == "neutral" and neutral.neutral == 1
    fake = lambda text, **kwargs: [{"label": "positive", "score": .8},
                                    {"label": "negative", "score": .1},
                                    {"label": "neutral", "score": .1}]
    result = FinBertSentiment(predictor=fake).predict("A headline")
    assert result.label == "positive" and np.isclose(result.score, .7)


def test_finbert_many_preserves_per_headline_results_for_injected_predictor():
    calls = []

    def fake(text, **kwargs):
        calls.append(text)
        label = "negative" if "loss" in text else "positive"
        return [{"label": "positive", "score": .8 if label == "positive" else .1},
                {"label": "negative", "score": .1 if label == "positive" else .8},
                {"label": "neutral", "score": .1}]

    results = FinBertSentiment(predictor=fake).predict_many(["growth", "loss", "growth"], batch_size=2)
    assert [item.label for item in results] == ["positive", "negative", "positive"]
    assert calls == ["growth", "loss", "growth"]


def test_lazy_transformers_pipeline_uses_cpu_and_batches(monkeypatch):
    import sys

    pipeline_calls = []
    model_calls = []

    def pipeline(*args, **kwargs):
        pipeline_calls.append((args, kwargs))

        def predict(texts, **call_kwargs):
            model_calls.append((texts, call_kwargs))
            rows = texts if isinstance(texts, list) else [texts]
            return [[{"label": "positive", "score": .8}, {"label": "negative", "score": .1},
                     {"label": "neutral", "score": .1}] if "growth" in text else
                    [{"label": "positive", "score": .1}, {"label": "negative", "score": .8},
                     {"label": "neutral", "score": .1}] for text in rows]

        return predict

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=pipeline))
    classifier = FinBertSentiment()
    assert classifier._predictor is None and not pipeline_calls
    results = classifier.predict_many(["growth", "loss", "growth"], batch_size=2)
    assert pipeline_calls[0][1]["device"] == -1
    assert pipeline_calls[0][1]["top_k"] is None
    assert pipeline_calls[0][1]["trust_remote_code"] is False
    assert [len(items) for items, _ in model_calls] == [2, 1]
    assert [item.label for item in results] == ["positive", "negative", "positive"]


def test_news_alignment_respects_close_weekends_holidays_and_as_of_clock():
    source = pd.DataFrame({"headline": ["before close", "after close", "weekend"],
        "ticker": ["TCS.NS"] * 3,
        "published_at": pd.to_datetime(["2024-01-02T09:00:00+05:30",
            "2024-01-02T16:00:00+05:30", "2024-01-06T10:00:00+05:30"]),
        "sentiment": ["positive", "negative", "neutral"],
        "sentiment_score": [.8, -.7, 0.0]})
    sessions = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"])
    aligned = align_news_to_sessions(source, sessions, as_of="2024-01-05")
    assert aligned.session_date.tolist() == [sessions[0], sessions[1]]
    all_rows = align_news_to_sessions(source, sessions)
    assert all_rows.session_date.iloc[-1] == sessions[-1]
    features = sentiment_features_for_ticker(sessions, all_rows, "TCS.NS")
    assert features.loc[sessions[0], "news_count"] == 1
    assert features.loc[sessions[2], "news_count"] == 0
    assert features.loc[sessions[3], "news_count"] == 1
    assert features.loc[sessions[3], "news_observed"] == 1
    aggregate = aggregate_daily_sentiment(all_rows)
    assert aggregate.news_count.sum() == 3


def test_sentiment_features_use_nothing_after_each_session_close():
    news = pd.DataFrame({"headline": ["market rises", "market falls"],
        "ticker": ["TCS.NS", "TCS.NS"],
        "published_at": pd.to_datetime(["2024-01-02T10:00:00+05:30", "2024-01-02T16:00:00+05:30"]),
        "sentiment": ["positive", "negative"], "sentiment_score": [1.0, -1.0]})
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    aligned = align_news_to_sessions(news, dates)
    features = sentiment_features_for_ticker(dates, aligned, "TCS.NS")
    assert features.loc[dates[0], "sentiment_mean"] == 1.0
    assert features.loc[dates[1], "sentiment_mean"] == -1.0


def test_event_impact_excludes_unmatured_forward_returns():
    dates = pd.bdate_range("2024-01-02", periods=4)
    news = pd.DataFrame({"headline": ["event", "latest"], "ticker": ["TCS.NS"] * 2,
        "session_date": dates[[0, 2]], "sentiment": ["positive", "negative"],
        "sentiment_score": [.8, -.7], "source": ["Feed", "Feed"]})
    close = pd.Series([100, 105, 99, 110], index=dates)
    result = event_impact(news, {"TCS.NS": close}, horizon_sessions=1, as_of=dates[2])
    assert len(result) == 1
    assert result.iloc[0].session_date == dates[0]
    assert np.isclose(result.iloc[0].forward_return, .05)


def test_news_model_sets_use_purged_train_validation_and_final_test_only():
    rng = np.random.default_rng(24)
    index = pd.bdate_range("2020-01-01", periods=400)
    technical = pd.DataFrame(rng.normal(size=(400, 3)), index=index, columns=["rsi", "macd", "vol"])
    sentiment = pd.DataFrame(rng.normal(size=(400, 2)), index=index, columns=["sent", "volume"])
    target = pd.Series((technical.rsi + sentiment.sent > 0).astype(float), index=index)
    target.iloc[-1] = np.nan  # final next-session outcome has not matured
    result, details = evaluate_news_feature_sets(technical, sentiment, target, seed=4)
    assert set(result.model) == {"A · Technical only", "B · Sentiment only",
                                 "C · Technical + sentiment", "Majority baseline"}
    assert all("test_brier_score" in result.columns for _ in [0])
    changed = technical.copy()
    changed.iloc[int(len(changed) * .8):] = 1e7
    changed_result, changed_details = evaluate_news_feature_sets(changed, sentiment, target, seed=4)
    model_a = details["feature_sets"]["A · Technical only"]["model"]
    changed_a = changed_details["feature_sets"]["A · Technical only"]["model"]
    assert np.allclose(model_a.named_steps["standardscaler"].mean_, changed_a.named_steps["standardscaler"].mean_)
    assert len(changed_result) == 4
