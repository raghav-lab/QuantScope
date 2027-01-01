"""Point-in-time event-driven market replay with virtual cash accounting."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quantscope.analytics.indicators import rsi, technical_features
from quantscope.analytics.metrics import performance_metrics
from quantscope.config import BENCHMARK_TICKER, PUBLIC_DEMO
from quantscope.ml.pipeline import make_dataset

OWNER_HUMAN = "Human"
OWNER_ML = "ML strategy"
OWNER_MA = "Moving-average crossover"
OWNER_RSI = "RSI strategy"
OWNER_HOLD = "Buy and hold"
OWNER_NIFTY = "Synthetic market index benchmark" if PUBLIC_DEMO else "NIFTY 50 benchmark"
DEFAULT_OWNERS = (OWNER_HUMAN, OWNER_ML, OWNER_MA, OWNER_RSI, OWNER_HOLD, OWNER_NIFTY)
BAR_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


@dataclass(frozen=True)
class ReplayConfig:
    """Immutable assumptions that make a replay reproducible."""

    start_date: str
    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 5.0
    seed: int = 17
    ma_fast: int = 20
    ma_slow: int = 50
    rsi_window: int = 14
    rsi_entry: float = 30.0
    rsi_exit: float = 70.0
    ml_min_train: int = 252
    ml_probability_threshold: float = 0.5

    def __post_init__(self) -> None:
        if not np.isfinite(self.initial_capital) or self.initial_capital <= 0:
            raise ValueError("initial_capital must be finite and positive.")
        if (not np.isfinite(self.transaction_cost_bps) or not np.isfinite(self.slippage_bps)
                or self.transaction_cost_bps < 0 or self.slippage_bps < 0):
            raise ValueError("Transaction costs and slippage must be finite and nonnegative.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError("seed must be an integer.")
        if self.ma_fast < 2 or self.ma_slow <= self.ma_fast:
            raise ValueError("Moving-average windows must satisfy 2 <= fast < slow.")
        if self.rsi_window < 2 or not 0 < self.rsi_entry < self.rsi_exit < 100:
            raise ValueError("Invalid RSI configuration.")
        if self.ml_min_train < 50 or not 0 < self.ml_probability_threshold < 1:
            raise ValueError("Invalid ML training size or probability threshold.")


class ReplayEngine:
    """Run deterministic daily events while exposing only data through the clock.

    `market` contains raw (unadjusted) OHLCV and optional `Dividends` and
    `Stock Splits` columns. At each open, the ledger credits ex-date dividends,
    adjusts share counts and pending orders for splits, and then fills eligible
    orders. Signal generation uses bars through the just-completed close only.
    A saved replay can be recreated by applying the persisted command journal.
    """

    def __init__(
        self,
        market: Mapping[str, pd.DataFrame],
        config: ReplayConfig,
        *,
        session_id: str | None = None,
        store: Any | None = None,
        initialize: bool = True,
    ) -> None:
        self.session_id = session_id or str(uuid4())
        self.config = config
        self.store = store
        self.market = self._validate_market(market)
        requested = pd.Timestamp(config.start_date).normalize()
        all_dates = sorted(set().union(*(set(frame.index) for frame in self.market.values())))
        eligible = [date for date in all_dates if date >= requested]
        if not eligible:
            raise ValueError("No market session is available on or after the requested start date.")
        self.current_date = eligible[0]
        self.trading_dates = pd.DatetimeIndex(all_dates)
        self.initial_date = self.current_date
        self.portfolios: dict[str, dict[str, Any]] = {
            owner: {
                "cash": float(config.initial_capital), "holdings": {}, "average_cost": {},
                "realized_pnl": 0.0, "dividends": 0.0, "costs": 0.0,
                "equity_history": [], "closed_trade_returns": [],
            }
            for owner in DEFAULT_OWNERS
        }
        self.orders: list[dict[str, Any]] = []
        self.pending_order_ids: list[str] = []
        self.trades: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.commands: list[dict[str, Any]] = []
        self._order_counter = 0
        if initialize:
            self._mark_close(self.current_date)
            self._queue_strategy_orders(self.current_date)
            self._emit("session_started", {"start_date": self.current_date.date().isoformat()})
            self._persist()

    @staticmethod
    def _validate_market(market: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        if not market:
            raise ValueError("At least one ticker history is required.")
        cleaned: dict[str, pd.DataFrame] = {}
        for ticker, source in market.items():
            symbol = str(ticker).strip().upper()
            if not symbol or not isinstance(source, pd.DataFrame) or source.empty:
                raise ValueError(f"Market history for {ticker!r} is empty or invalid.")
            frame = source.copy()
            missing = [column for column in BAR_COLUMNS if column not in frame]
            if missing:
                raise ValueError(f"{symbol} is missing replay columns: {', '.join(missing)}")
            if not isinstance(frame.index, pd.DatetimeIndex):
                frame.index = pd.to_datetime(frame.index, errors="coerce")
            if frame.index.tz is not None:
                frame.index = frame.index.tz_convert(None)
            frame.index = frame.index.normalize()
            frame = frame.loc[~frame.index.isna()].sort_index()
            frame = frame.loc[~frame.index.duplicated(keep="last")]
            for column in BAR_COLUMNS:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=list(BAR_COLUMNS))
            if (frame["Open"] <= 0).any() or (frame["Close"] <= 0).any():
                raise ValueError(f"{symbol} has nonpositive tradable prices.")
            if (frame["Volume"] < 0).any() or (frame["High"] < frame[["Open", "Low", "Close"]].max(axis=1)).any() or (
                frame["Low"] > frame[["Open", "High", "Close"]].min(axis=1)
            ).any():
                raise ValueError(f"{symbol} contains invalid OHLCV bars.")
            if "Dividends" not in frame:
                frame["Dividends"] = 0.0
            if "Stock Splits" not in frame:
                frame["Stock Splits"] = 0.0
            frame["Dividends"] = pd.to_numeric(frame["Dividends"], errors="coerce").fillna(0.0)
            frame["Stock Splits"] = pd.to_numeric(frame["Stock Splits"], errors="coerce").fillna(0.0)
            if not np.isfinite(frame[["Dividends", "Stock Splits"]].to_numpy(dtype=float)).all():
                raise ValueError(f"{symbol} contains nonfinite corporate-action values.")
            if (frame["Dividends"] < 0).any() or (frame["Stock Splits"] < 0).any():
                raise ValueError(f"{symbol} has a negative corporate-action value.")
            if frame.empty:
                raise ValueError(f"No valid replay rows remain for {symbol}.")
            cleaned[symbol] = frame
        return cleaned

    @property
    def available_tickers(self) -> tuple[str, ...]:
        return tuple(sorted(self.market))

    def bars_as_of(self, ticker: str, as_of: str | pd.Timestamp | None = None) -> pd.DataFrame:
        """Return the only market view usable by a decision at the replay clock."""
        symbol = ticker.strip().upper()
        if symbol not in self.market:
            raise ValueError(f"Unknown ticker: {ticker}")
        clock = self.current_date if as_of is None else pd.Timestamp(as_of).normalize()
        if clock > self.current_date:
            raise ValueError("The replay cannot expose bars beyond its current clock.")
        return self.market[symbol].loc[self.market[symbol].index <= clock].copy()

    def place_order(self, ticker: str, side: str, shares: float) -> dict[str, Any]:
        """Queue a human market order for the next available session open."""
        symbol, direction = ticker.strip().upper(), side.strip().upper()
        if symbol not in self.market:
            raise ValueError(f"Unknown ticker: {ticker}")
        if direction not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL.")
        if not np.isfinite(shares) or shares <= 0:
            raise ValueError("shares must be finite and positive.")
        if direction == "SELL" and shares > self.portfolios[OWNER_HUMAN]["holdings"].get(symbol, 0) + 1e-9:
            raise ValueError("Sell quantity exceeds available shares.")
        order = self._new_order(OWNER_HUMAN, symbol, direction, float(shares), self.current_date)
        self.commands.append({"type": "order", "ticker": symbol, "side": direction, "shares": float(shares)})
        self._emit("order_queued", order.copy())
        self._persist()
        return order

    def advance(self, period: str = "day") -> pd.Timestamp:
        """Advance one day/week/month of market sessions, processing every event."""
        step = {"day": 1, "week": 5, "month": 21}.get(period.strip().lower())
        if step is None:
            raise ValueError("period must be day, week, or month.")
        current_position = self.trading_dates.get_loc(self.current_date)
        target_position = min(current_position + step, len(self.trading_dates) - 1)
        if target_position == current_position:
            return self.current_date
        self.commands.append({"type": "advance", "period": period.strip().lower()})
        for day in self.trading_dates[current_position + 1:target_position + 1]:
            self.current_date = day
            self._process_open(day)
            self._mark_close(day)
            self._emit("session_close", {"date": day.date().isoformat()})
            self._queue_strategy_orders(day)
        self._persist()
        return self.current_date

    def _process_open(self, day: pd.Timestamp) -> None:
        for ticker, frame in self.market.items():
            if day not in frame.index:
                continue
            bar = frame.loc[day]
            split = float(bar["Stock Splits"])
            dividend = float(bar["Dividends"])
            for owner, portfolio in self.portfolios.items():
                shares = portfolio["holdings"].get(ticker, 0.0)
                if shares and dividend:
                    cash = shares * dividend
                    portfolio["cash"] += cash
                    portfolio["dividends"] += cash
                    self._emit("dividend", {"owner": owner, "ticker": ticker, "shares": shares, "cash": cash})
                if shares and split and split != 1.0:
                    portfolio["holdings"][ticker] = shares * split
                    portfolio["average_cost"][ticker] /= split
                    self._emit("split", {"owner": owner, "ticker": ticker, "ratio": split})
            if split and split != 1.0:
                for order in self.orders:
                    if order["order_id"] in self.pending_order_ids and order["ticker"] == ticker:
                        order["shares"] *= split
                self._emit("pending_orders_adjusted_for_split", {"ticker": ticker, "ratio": split})
        pending = list(self.pending_order_ids)
        for order_id in pending:
            order = self._order_by_id(order_id)
            if day in self.market[order["ticker"]].index:
                self._execute_order(order, day)

    def _execute_order(self, order: dict[str, Any], day: pd.Timestamp) -> None:
        portfolio = self.portfolios[order["owner"]]
        bar = self.market[order["ticker"]].loc[day]
        slip = self.config.slippage_bps / 10_000
        direction = order["side"]
        reference_open = float(bar["Open"])
        price = reference_open * (1 + slip if direction == "BUY" else 1 - slip)
        quantity = float(order["shares"])
        fee = quantity * price * self.config.transaction_cost_bps / 10_000
        slippage_cost = quantity * abs(price - reference_open)
        holdings = portfolio["holdings"].get(order["ticker"], 0.0)
        if direction == "BUY" and quantity * price + fee > portfolio["cash"] + 1e-9:
            order.update(status="rejected", reason="insufficient cash", filled_date=day.date().isoformat())
            self.pending_order_ids.remove(order["order_id"])
            self._emit("order_rejected", {"order_id": order["order_id"], "reason": "insufficient cash"})
            return
        if direction == "SELL" and quantity > holdings + 1e-9:
            order.update(status="rejected", reason="insufficient shares", filled_date=day.date().isoformat())
            self.pending_order_ids.remove(order["order_id"])
            self._emit("order_rejected", {"order_id": order["order_id"], "reason": "insufficient shares"})
            return
        if direction == "BUY":
            old_basis = portfolio["average_cost"].get(order["ticker"], 0.0) * holdings
            portfolio["cash"] -= quantity * price + fee
            portfolio["holdings"][order["ticker"]] = holdings + quantity
            portfolio["average_cost"][order["ticker"]] = (old_basis + quantity * price + fee) / (holdings + quantity)
            realized = None
        else:
            basis = portfolio["average_cost"].get(order["ticker"], 0.0)
            realized = quantity * price - fee - quantity * basis
            portfolio["cash"] += quantity * price - fee
            portfolio["realized_pnl"] += realized
            portfolio["holdings"][order["ticker"]] = max(0.0, holdings - quantity)
            if portfolio["holdings"][order["ticker"]] <= 1e-9:
                portfolio["holdings"].pop(order["ticker"], None)
                portfolio["average_cost"].pop(order["ticker"], None)
            portfolio["closed_trade_returns"].append(realized / max(quantity * basis, 1e-9))
        portfolio["costs"] += fee + slippage_cost
        order.update(status="filled", filled_date=day.date().isoformat(), fill_price=price,
                     fee=fee, slippage_cost=slippage_cost)
        self.pending_order_ids.remove(order["order_id"])
        trade = {"owner": order["owner"], "ticker": order["ticker"], "side": direction,
                 "shares": quantity, "date": day.date().isoformat(), "fill_price": price,
                 "fee": fee, "slippage_cost": slippage_cost, "total_cost": fee + slippage_cost,
                 "realized_pnl": realized, "order_id": order["order_id"]}
        self.trades.append(trade)
        self._emit("order_filled", trade)

    def _mark_close(self, day: pd.Timestamp) -> None:
        for owner, portfolio in self.portfolios.items():
            market_value = 0.0
            unrealized = 0.0
            for ticker, shares in portfolio["holdings"].items():
                available = self.market[ticker].loc[self.market[ticker].index <= day]
                if available.empty:
                    continue
                close = float(available["Close"].iloc[-1])
                market_value += shares * close
                unrealized += shares * (close - portfolio["average_cost"].get(ticker, 0.0))
            equity = float(portfolio["cash"] + market_value)
            portfolio["equity_history"].append({"date": day.date().isoformat(), "cash": float(portfolio["cash"]),
                "market_value": float(market_value), "equity": equity, "unrealized_pnl": float(unrealized),
                "realized_pnl": float(portfolio["realized_pnl"]), "dividends": float(portfolio["dividends"]),
                "costs": float(portfolio["costs"])})

    def _queue_strategy_orders(self, day: pd.Timestamp) -> None:
        investable = [ticker for ticker in self.available_tickers if ticker != BENCHMARK_TICKER]
        bars_by_ticker: dict[str, pd.DataFrame] = {}
        signals_by_ticker: dict[str, pd.DataFrame] = {}
        for ticker in self.available_tickers:
            bars = self.market[ticker].loc[self.market[ticker].index <= day]
            if bars.empty or day not in bars.index:
                continue
            bars_by_ticker[ticker] = bars
            signals_by_ticker[ticker] = self._point_in_time_adjusted(bars)
        for owner in (OWNER_ML, OWNER_MA, OWNER_RSI, OWNER_HOLD, OWNER_NIFTY):
            portfolio = self.portfolios[owner]
            for ticker in self.available_tickers:
                if owner == OWNER_NIFTY and ticker != BENCHMARK_TICKER:
                    continue
                if owner != OWNER_NIFTY and ticker == BENCHMARK_TICKER:
                    continue
                bars = bars_by_ticker.get(ticker)
                if bars is None:
                    continue
                desired = self._desired_position(owner, bars, signal_bars=signals_by_ticker[ticker])
                held = portfolio["holdings"].get(ticker, 0.0)
                pending = [self._order_by_id(order_id) for order_id in self.pending_order_ids]
                has_queued = any(o["owner"] == owner and o["ticker"] == ticker for o in pending)
                if has_queued:
                    continue
                if desired and held <= 1e-9:
                    denominator = 1 if owner == OWNER_NIFTY else max(len(investable), 1)
                    budget = self.config.initial_capital / denominator * 0.98
                    shares = math.floor(budget / float(bars["Close"].iloc[-1]))
                    if shares > 0:
                        order = self._new_order(owner, ticker, "BUY", float(shares), day)
                        self._emit("strategy_order_queued", order.copy())
                elif not desired and held > 1e-9:
                    order = self._new_order(owner, ticker, "SELL", float(held), day)
                    self._emit("strategy_order_queued", order.copy())

    def _desired_position(self, owner: str, bars: pd.DataFrame,
                          *, signal_bars: pd.DataFrame | None = None) -> bool:
        if owner in {OWNER_HOLD, OWNER_NIFTY}:
            return True
        signal_bars = signal_bars if signal_bars is not None else self._point_in_time_adjusted(bars)
        close = signal_bars["Close"]
        if owner == OWNER_MA:
            if len(close) < self.config.ma_slow:
                return False
            return bool(close.rolling(self.config.ma_fast).mean().iloc[-1] > close.rolling(self.config.ma_slow).mean().iloc[-1])
        if owner == OWNER_RSI:
            values = rsi(close, self.config.rsi_window)
            state = False
            for value in values.dropna():
                if value <= self.config.rsi_entry:
                    state = True
                elif value >= self.config.rsi_exit:
                    state = False
            return state
        if owner == OWNER_ML:
            # The 50-session moving-average feature and the next-close label
            # remove roughly 50 rows. Skip feature construction until the
            # configured minimum can possibly be satisfied.
            if len(signal_bars) - 50 < self.config.ml_min_train:
                return False
            try:
                features, target = make_dataset(signal_bars)
                current = technical_features(signal_bars).reindex(columns=features.columns).iloc[[-1]]
                if len(target) < self.config.ml_min_train or target.nunique() < 2 or current.isna().any(axis=None):
                    return False
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=self.config.seed))
                model.fit(features, target)
                probability = float(model.predict_proba(current)[0, list(model.classes_).index(1)])
                return probability >= self.config.ml_probability_threshold
            except (ValueError, KeyError, IndexError):
                return False
        raise ValueError(f"Unknown replay competitor: {owner}")

    @staticmethod
    def _point_in_time_adjusted(bars: pd.DataFrame) -> pd.DataFrame:
        """Build a total-return-style signal series using actions known by its last date.

        Splits rescale earlier OHLC down and volume up. Cash distributions apply
        the standard `(prior close - dividend) / prior close` adjustment to
        earlier prices. Only action rows present in the bounded input are used.
        The trade ledger continues to use raw prices and explicit cash actions.
        """
        splits = (pd.to_numeric(bars["Stock Splits"], errors="coerce").fillna(0.0)
                 if "Stock Splits" in bars else pd.Series(0.0, index=bars.index))
        dividends = (pd.to_numeric(bars["Dividends"], errors="coerce").fillna(0.0)
                     if "Dividends" in bars else pd.Series(0.0, index=bars.index))
        split_mask = splits.ne(0.0) & splits.ne(1.0)
        action_positions = np.flatnonzero((split_mask | dividends.gt(0.0)).to_numpy())
        if len(action_positions) == 0:
            return bars
        result = bars.copy()
        price_columns = ["Open", "High", "Low", "Close"]
        for position in action_positions:
            if position == 0:
                continue
            ratio = float(splits.iloc[position])
            if ratio and ratio != 1.0:
                result.iloc[:position, result.columns.get_indexer(price_columns)] /= ratio
                volume_column = result.columns.get_loc("Volume")
                result.iloc[:position, volume_column] *= ratio
            dividend = float(dividends.iloc[position])
            if dividend > 0.0:
                prior_close = float(result["Close"].iloc[position - 1])
                if prior_close > dividend:
                    result.iloc[:position, result.columns.get_indexer(price_columns)] *= (
                        (prior_close - dividend) / prior_close
                    )
        return result

    def _new_order(self, owner: str, ticker: str, side: str, shares: float, placed_on: pd.Timestamp) -> dict[str, Any]:
        self._order_counter += 1
        order = {"order_id": f"{self.session_id[:8]}-{self._order_counter:06d}", "owner": owner,
                 "ticker": ticker, "side": side, "shares": float(shares),
                 "placed_date": pd.Timestamp(placed_on).date().isoformat(), "status": "queued"}
        self.orders.append(order)
        self.pending_order_ids.append(order["order_id"])
        return order

    def _order_by_id(self, order_id: str) -> dict[str, Any]:
        return next(order for order in self.orders if order["order_id"] == order_id)

    def _emit(self, kind: str, payload: Mapping[str, Any]) -> None:
        self.events.append({"sequence": len(self.events) + 1, "date": self.current_date.date().isoformat(),
                            "kind": kind, "payload": dict(payload)})

    def summary(self) -> pd.DataFrame:
        """Current realized/unrealized P&L and risk metrics for all competitors."""
        rows = []
        for owner, portfolio in self.portfolios.items():
            history = pd.DataFrame(portfolio["equity_history"])
            equity = history["equity"] if not history.empty else pd.Series([self.config.initial_capital])
            returns = equity.pct_change().dropna()
            metrics = performance_metrics(returns)
            current = portfolio["equity_history"][-1] if portfolio["equity_history"] else {}
            rows.append({"Competitor": owner, "Date": self.current_date.date().isoformat(),
                "Portfolio value": float(current.get("equity", self.config.initial_capital)),
                "Cash": float(portfolio["cash"]), "Realized P&L": float(portfolio["realized_pnl"]),
                "Unrealized P&L": float(current.get("unrealized_pnl", 0.0)),
                "Total return": float(current.get("equity", self.config.initial_capital) / self.config.initial_capital - 1),
                "Annualized volatility": float(metrics["annualized_volatility"]),
                "Max drawdown": float(metrics["max_drawdown"]), "Sharpe": float(metrics["sharpe"]),
                "Win rate": float(np.mean(np.asarray(portfolio["closed_trade_returns"]) > 0)) if portfolio["closed_trade_returns"] else float("nan"),
                "Transaction costs": float(portfolio["costs"]), "Dividends": float(portfolio["dividends"])})
        return pd.DataFrame(rows)

    def equity_frame(self) -> pd.DataFrame:
        """Return one row per recorded session and competitor."""
        records = []
        for owner, portfolio in self.portfolios.items():
            for row in portfolio["equity_history"]:
                records.append({"Competitor": owner, **row})
        return pd.DataFrame(records)

    def state_digest(self) -> str:
        """Stable hash for reproducibility checks, excluding storage metadata."""
        payload = {"date": self.current_date.date().isoformat(), "portfolios": self.portfolios,
                   "orders": self.orders, "trades": self.trades, "events": self.events,
                   "pending": self.pending_order_ids}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode()).hexdigest()

    def _snapshot(self) -> dict[str, Any]:
        return {"current_date": self.current_date.date().isoformat(), "portfolios": self.portfolios,
                "orders": self.orders, "pending_order_ids": self.pending_order_ids, "trades": self.trades,
                "events": self.events, "commands": self.commands, "order_counter": self._order_counter}

    def _persist(self) -> None:
        if self.store is not None:
            self.store.save(self)

    @classmethod
    def _from_snapshot(
        cls, market: Mapping[str, pd.DataFrame], config: ReplayConfig, snapshot: Mapping[str, Any],
        *, session_id: str, store: Any | None = None,
    ) -> "ReplayEngine":
        engine = cls(market, config, session_id=session_id, store=store, initialize=False)
        engine.current_date = pd.Timestamp(snapshot["current_date"])
        engine.initial_date = pd.Timestamp(config.start_date).normalize()
        engine.portfolios = dict(snapshot["portfolios"])
        engine.orders = list(snapshot["orders"])
        engine.pending_order_ids = list(snapshot["pending_order_ids"])
        engine.trades = list(snapshot["trades"])
        engine.events = list(snapshot["events"])
        engine.commands = list(snapshot["commands"])
        engine._order_counter = int(snapshot["order_counter"])
        return engine

    @classmethod
    def _market_json(cls, market: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
        output = {}
        for ticker, frame in market.items():
            output[ticker] = {"dates": [d.date().isoformat() for d in frame.index],
                              "columns": list(frame.columns), "values": frame.to_numpy(dtype=float).tolist()}
        return output

    @classmethod
    def _market_from_json(cls, payload: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
        return {ticker: pd.DataFrame(item["values"], columns=item["columns"],
                                     index=pd.to_datetime(item["dates"])) for ticker, item in payload.items()}

    @classmethod
    def _json_default(cls, value: Any) -> Any:
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        raise TypeError(f"Cannot serialize replay value {type(value).__name__}.")

    def export_snapshot(self) -> dict[str, Any]:
        """Package local raw market snapshot and ledger state for SQLite storage."""
        return {"config": asdict(self.config), "market": self._market_json(self.market), "snapshot": self._snapshot()}
