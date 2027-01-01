"""Provenance-aware CSV news pipeline with lazy optional FinBERT sentiment."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from datetime import time
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from quantscope.data.preprocessing import validate_ticker

MAX_NEWS_BYTES = 10 * 1024 * 1024
MAX_NEWS_ROWS = 50_000
MAX_HEADLINE_CHARS = 2_000
NEWS_COLUMNS = ("headline", "published_at", "ticker", "source")
OPTIONAL_COLUMNS = ("source_url", "retrieved_at")
COMPANY_ALIASES = {
    "RELIANCE.NS": ("RELIANCE", "RELIANCE INDUSTRIES"),
    "TCS.NS": ("TCS", "TATA CONSULTANCY SERVICES"),
    "INFY.NS": ("INFOSYS", "INFY"),
    "HDFCBANK.NS": ("HDFC BANK", "HDFCBANK"),
    "ICICIBANK.NS": ("ICICI BANK", "ICICIBANK"),
    "SBIN.NS": ("STATE BANK OF INDIA", "SBI", "SBIN"),
}


@dataclass(frozen=True)
class SentimentResult:
    """Per-headline class scores and the classifier provenance label."""

    label: str
    positive: float
    negative: float
    neutral: float
    score: float
    method: str


def clean_headline(value: Any) -> str:
    """Strip markup/control characters while keeping original readable wording."""
    if not isinstance(value, str):
        raise ValueError("Headline must be text.")
    text = html.unescape(re.sub(r"<[^>]*>", " ", value))
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    text = " ".join(text.split()).strip()
    if not text or len(text) > MAX_HEADLINE_CHARS:
        raise ValueError("Headline must contain 1–2,000 visible characters.")
    return text


def _parse_publication(value: Any, source_timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Invalid publication timestamp.")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(source_timezone, ambiguous="raise", nonexistent="raise")
    return timestamp.tz_convert("Asia/Kolkata")


def import_news_csv(contents: bytes, *, source_timezone: str = "Asia/Kolkata") -> pd.DataFrame:
    """Validate user-provided headline provenance and remove exact duplicates.

    Required schema: `headline,published_at,ticker,source`; optional fields are
    `source_url,retrieved_at`. Naive timestamps are interpreted using the
    explicitly supplied source timezone, defaulting to India local time.
    """
    if len(contents) > MAX_NEWS_BYTES:
        raise ValueError("News CSV exceeds the 10 MiB upload limit.")
    try:
        frame = pd.read_csv(pd.io.common.BytesIO(contents))
    except Exception as exc:
        raise ValueError(f"Could not read news CSV: {exc}") from exc
    missing = [column for column in NEWS_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"News CSV is missing required columns: {', '.join(missing)}")
    if len(frame) > MAX_NEWS_ROWS:
        raise ValueError("News CSV exceeds the 50,000-row limit.")
    if frame.empty:
        raise ValueError("News CSV contains no headline rows.")
    data = frame.loc[:, [*NEWS_COLUMNS, *(column for column in OPTIONAL_COLUMNS if column in frame.columns)]].copy()
    data["headline"] = data["headline"].map(clean_headline)
    data["ticker"] = data["ticker"].map(validate_ticker)
    data["source"] = data["source"].astype(str).str.strip()
    if data[["ticker", "source"]].eq("").any(axis=None):
        raise ValueError("Every row needs a ticker and source name.")
    data["published_at"] = data["published_at"].map(lambda value: _parse_publication(value, source_timezone))
    if "source_url" not in data:
        data["source_url"] = ""
    data["source_url"] = data["source_url"].fillna("").astype(str).str.strip()
    for value in data["source_url"]:
        if value:
            parsed = urlparse(value)
            if parsed.scheme not in {"https", "http"} or not parsed.netloc:
                raise ValueError("source_url values must be absolute HTTP(S) URLs.")
    if "retrieved_at" in data:
        data["retrieved_at"] = data["retrieved_at"].map(lambda value: _parse_publication(value, "UTC") if pd.notna(value) else pd.NaT)
    else:
        data["retrieved_at"] = pd.Timestamp.now(tz="UTC")
    data["published_at"] = pd.to_datetime(data["published_at"])
    data["retrieved_at"] = pd.to_datetime(data["retrieved_at"], utc=True)
    data["_title_key"] = data["headline"].str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()
    data["_url_key"] = data["source_url"].str.casefold().str.rstrip("/")
    data["_minute"] = data["published_at"].dt.floor("min")
    data["_dedupe_key"] = np.where(data["_url_key"].ne(""), "url:" + data["_url_key"],
        "title:" + data["ticker"] + "|" + data["_title_key"] + "|" + data["_minute"].astype(str))
    data = data.drop_duplicates("_dedupe_key", keep="first")
    return data.drop(columns=["_title_key", "_url_key", "_minute", "_dedupe_key"]).sort_values(
        ["published_at", "ticker"], kind="stable").reset_index(drop=True)


def link_ticker_by_company_name(headline: str, tickers: list[str]) -> list[str]:
    """Match explicit company aliases; this is a transparent linker, not general NER."""
    text = clean_headline(headline).casefold()
    output = []
    for ticker in tickers:
        symbol = ticker.strip().upper()
        aliases = COMPANY_ALIASES.get(symbol, (symbol.split(".")[0],))
        if any(re.search(rf"(?<!\w){re.escape(alias.casefold())}(?!\w)", text) for alias in aliases):
            output.append(symbol)
    return output


class LexiconSentiment:
    """Small explainable CPU fallback; not presented as a finance-trained model."""

    positive_words = {"growth", "profit", "beats", "surge", "gain", "upgrade", "strong", "record", "rally", "buyback"}
    negative_words = {"loss", "decline", "misses", "crash", "fraud", "downgrade", "weak", "fall", "selloff", "default"}

    def predict(self, headline: str) -> SentimentResult:
        words = re.findall(r"[a-z]+", clean_headline(headline).casefold())
        positive, negative = sum(word in self.positive_words for word in words), sum(word in self.negative_words for word in words)
        if positive == negative:
            scores = (0.0, 0.0, 1.0)
            label = "neutral"
        elif positive > negative:
            scores = (1.0, 0.0, 0.0)
            label = "positive"
        else:
            scores = (0.0, 1.0, 0.0)
            label = "negative"
        return SentimentResult(label, *scores, float(scores[0] - scores[1]), "lexicon baseline")


class FinBertSentiment:
    """Opt-in CPU FinBERT wrapper; model import/download happens only on use."""

    def __init__(self, predictor: Any | None = None, model_name: str = "ProsusAI/finbert") -> None:
        self._predictor = predictor
        self._pipeline_predictor = predictor is None
        self.model_name = model_name

    def _load(self) -> Any:
        if self._predictor is None:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise RuntimeError("Install the optional extra with `pip install -e '.[nlp]'` for FinBERT.") from exc
            self._predictor = pipeline("text-classification", model=self.model_name,
                                       tokenizer=self.model_name, device=-1, top_k=None,
                                       trust_remote_code=False)
        return self._predictor

    @staticmethod
    def _result(predictions: list[dict[str, Any]], model_name: str) -> SentimentResult:
        scores = {str(row["label"]).casefold(): float(row["score"]) for row in predictions}
        positive, negative, neutral = (scores.get(name, 0.0) for name in ("positive", "negative", "neutral"))
        total = positive + negative + neutral
        if not np.isfinite(total) or total <= 0:
            raise ValueError("FinBERT returned invalid class scores.")
        positive, negative, neutral = positive / total, negative / total, neutral / total
        label = max(((positive, "positive"), (negative, "negative"), (neutral, "neutral")))[1]
        return SentimentResult(label, positive, negative, neutral, positive - negative,
                               f"FinBERT:{model_name}")

    def predict_many(self, headlines: list[str], *, batch_size: int = 8) -> list[SentimentResult]:
        """Score headlines in small CPU batches when using the Hugging Face pipeline."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        cleaned = [clean_headline(headline) for headline in headlines]
        if not cleaned:
            return []
        if not self._pipeline_predictor:
            predictor = self._load()
            results = []
            for headline in cleaned:
                predictions = predictor(headline, truncation=True, max_length=512)
                if predictions and isinstance(predictions[0], list):
                    predictions = predictions[0]
                results.append(self._result(predictions, self.model_name))
            return results
        predictor = self._load()
        results: list[SentimentResult] = []
        for offset in range(0, len(cleaned), batch_size):
            batch = cleaned[offset:offset + batch_size]
            predictions = predictor(batch, truncation=True, max_length=512, batch_size=batch_size)
            if len(batch) == 1 and predictions and isinstance(predictions[0], dict):
                grouped = [predictions]
            else:
                grouped = predictions
            if not isinstance(grouped, list) or len(grouped) != len(batch):
                raise ValueError("FinBERT returned an unexpected batch shape.")
            for rows in grouped:
                if isinstance(rows, dict):
                    rows = [rows]
                if not isinstance(rows, list):
                    raise ValueError("FinBERT returned an unexpected class-score shape.")
                results.append(self._result(rows, self.model_name))
        return results

    def predict(self, headline: str) -> SentimentResult:
        return self.predict_many([headline], batch_size=1)[0]


def analyze_headlines(frame: pd.DataFrame, classifier: Any | None = None) -> pd.DataFrame:
    """Run a supplied classifier and retain per-headline provenance."""
    classifier = classifier or LexiconSentiment()
    data = frame.copy()
    if hasattr(classifier, "predict_many"):
        results = classifier.predict_many(data["headline"].tolist())
    else:
        results = [classifier.predict(headline) for headline in data["headline"]]
    data["sentiment"] = [item.label for item in results]
    data["positive"] = [item.positive for item in results]
    data["negative"] = [item.negative for item in results]
    data["neutral"] = [item.neutral for item in results]
    data["sentiment_score"] = [item.score for item in results]
    data["classifier"] = [item.method for item in results]
    return data


def align_news_to_sessions(news: pd.DataFrame, sessions: pd.DatetimeIndex | pd.Series,
                           *, close_time: time = time(15, 30), as_of: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Assign a headline to the first eligible close, never a past session.

    Publications through 15:30 Asia/Kolkata on an exchange session are
    available at that day's close. Later publications, weekends, and holidays
    move to the next session present in `sessions`. Events beyond `as_of` are
    removed rather than leaked into a historical feature row.
    """
    session_dates = pd.DatetimeIndex(pd.to_datetime(sessions)).normalize().unique().sort_values()
    if session_dates.empty:
        raise ValueError("At least one actual market session is required.")
    data = news.copy()
    if "published_at" not in data or "ticker" not in data:
        raise ValueError("News must include published_at and ticker provenance.")
    clock = None if as_of is None else pd.Timestamp(as_of)
    if clock is not None:
        if clock.tzinfo is not None:
            clock = clock.tz_convert("Asia/Kolkata").tz_localize(None)
        clock = clock.normalize()
    assigned = []
    for published in data["published_at"]:
        timestamp = pd.Timestamp(published)
        if timestamp.tzinfo is None:
            raise ValueError("Publication timestamps must include a timezone after import.")
        local = timestamp.tz_convert("Asia/Kolkata")
        date = local.normalize().tz_localize(None)
        is_session = date in session_dates
        if is_session and local.time().replace(tzinfo=None) <= close_time:
            position = session_dates.get_loc(date)
        else:
            position = int(session_dates.searchsorted(date, side="right" if is_session else "left"))
        assigned.append(session_dates[position] if position < len(session_dates) else pd.NaT)
    data["session_date"] = assigned
    data = data.dropna(subset=["session_date"])
    if clock is not None:
        data = data.loc[data["session_date"] <= clock]
    return data.sort_values(["session_date", "ticker", "published_at"], kind="stable").reset_index(drop=True)


def aggregate_daily_sentiment(aligned_news: pd.DataFrame) -> pd.DataFrame:
    """Aggregate company-specific sentiment and article volume by available close."""
    required = {"ticker", "session_date", "sentiment_score", "sentiment"}
    if not required.issubset(aligned_news.columns):
        raise ValueError(f"Aligned news requires columns: {', '.join(sorted(required))}.")
    data = aligned_news.copy()
    result = data.groupby(["ticker", "session_date"], observed=True).agg(
        news_count=("headline", "size") if "headline" in data else ("sentiment_score", "size"),
        sentiment_mean=("sentiment_score", "mean"), sentiment_std=("sentiment_score", "std"),
        positive_share=("sentiment", lambda value: (value == "positive").mean()),
        negative_share=("sentiment", lambda value: (value == "negative").mean()),
        neutral_share=("sentiment", lambda value: (value == "neutral").mean()),
    ).reset_index()
    result["sentiment_std"] = result["sentiment_std"].fillna(0.0)
    result["news_observed"] = 1
    return result


def sentiment_features_for_ticker(
    price_sessions: pd.DatetimeIndex | pd.Series, aligned_news: pd.DataFrame, ticker: str,
) -> pd.DataFrame:
    """Build a daily feature frame; missing-news days are neutral with an explicit flag."""
    sessions = pd.DatetimeIndex(pd.to_datetime(price_sessions)).normalize()
    features = aggregate_daily_sentiment(aligned_news.loc[aligned_news["ticker"].eq(ticker.upper())])
    features = features.set_index("session_date").reindex(sessions)
    features.index.name = "Date"
    features["ticker"] = ticker.upper()
    features["news_count"] = features["news_count"].fillna(0).astype(int)
    features["news_observed"] = features["news_observed"].fillna(0).astype(int)
    for column in ("sentiment_mean", "sentiment_std", "positive_share", "negative_share", "neutral_share"):
        features[column] = features[column].fillna(0.0)
    return features


def event_impact(
    aligned_news: pd.DataFrame,
    close_by_ticker: dict[str, pd.Series],
    *,
    horizon_sessions: int = 1,
    as_of: str | pd.Timestamp,
) -> pd.DataFrame:
    """Join observed forward returns only after their outcome date has matured."""
    if horizon_sessions < 1:
        raise ValueError("horizon_sessions must be at least one.")
    clock = pd.Timestamp(as_of)
    if clock.tzinfo is not None:
        clock = clock.tz_convert("Asia/Kolkata").tz_localize(None)
    clock = clock.normalize()
    records = []
    for ticker, close in close_by_ticker.items():
        prices = pd.to_numeric(close, errors="coerce").dropna().sort_index()
        if len(prices) <= horizon_sessions:
            continue
        forward = prices.shift(-horizon_sessions) / prices - 1
        outcome_dates = pd.Series(prices.index, index=prices.index).shift(-horizon_sessions)
        company = aligned_news.loc[aligned_news["ticker"].eq(ticker.upper())]
        for _, item in company.iterrows():
            date = pd.Timestamp(item["session_date"]).normalize()
            if date not in prices.index:
                continue
            outcome_date = outcome_dates.loc[date]
            if pd.isna(outcome_date) or pd.Timestamp(outcome_date).normalize() > clock:
                continue
            records.append({"ticker": ticker.upper(), "session_date": date,
                "outcome_date": pd.Timestamp(outcome_date), "headline": item.get("headline", ""),
                "source": item.get("source", ""), "sentiment": item.get("sentiment", "neutral"),
                "sentiment_score": float(item.get("sentiment_score", 0.0)),
                "forward_return": float(forward.loc[date])})
    return pd.DataFrame(records)
