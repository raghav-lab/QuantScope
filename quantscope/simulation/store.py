"""Transactional SQLite persistence for replay sessions and their event journal."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quantscope.config import DB_PATH
from quantscope.simulation.replay import ReplayConfig, ReplayEngine


class ReplayStore:
    """Keep replay snapshots, raw local bars, commands, trades, and events in SQLite."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS replay_sessions (
                session_id TEXT PRIMARY KEY, config_json TEXT NOT NULL,
                market_json TEXT NOT NULL, snapshot_json TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS replay_events (
                session_id TEXT NOT NULL, sequence INTEGER NOT NULL, event_date TEXT NOT NULL,
                kind TEXT NOT NULL, payload_json TEXT NOT NULL,
                PRIMARY KEY (session_id, sequence),
                FOREIGN KEY (session_id) REFERENCES replay_sessions(session_id) ON DELETE CASCADE)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS replay_trades (
                session_id TEXT NOT NULL, sequence INTEGER NOT NULL, owner TEXT NOT NULL,
                ticker TEXT NOT NULL, trade_date TEXT NOT NULL, side TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (session_id, sequence),
                FOREIGN KEY (session_id) REFERENCES replay_sessions(session_id) ON DELETE CASCADE)""")
            connection.execute("CREATE INDEX IF NOT EXISTS replay_events_by_date ON replay_events(session_id, event_date)")
            connection.execute("CREATE INDEX IF NOT EXISTS replay_trades_by_owner ON replay_trades(session_id, owner, trade_date)")
            connection.execute(
                "INSERT OR IGNORE INTO schema_migrations VALUES (?, ?)",
                (1, datetime.now(UTC).isoformat()),
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=20)
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def save(self, engine: ReplayEngine) -> None:
        """Atomically upsert state and append only new events/trades.

        The market snapshot is immutable per session, and the normalized journal
        is append-only. Persisting only rows after each table's sequence cursor
        avoids repeatedly rewriting the full replay journal on every day step.
        """
        exported = engine.export_snapshot()
        encode = lambda value: json.dumps(value, sort_keys=True, allow_nan=False, default=engine._json_default)
        now = datetime.now(UTC).isoformat()
        snapshot = dict(exported["snapshot"])
        snapshot.pop("events", None)
        snapshot.pop("trades", None)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT created_at, market_json FROM replay_sessions WHERE session_id=?", (engine.session_id,)
            ).fetchone()
            created_at = row[0] if row else now
            market_json = row[1] if row else encode(exported["market"])
            connection.execute("""INSERT INTO replay_sessions VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET config_json=excluded.config_json,
                snapshot_json=excluded.snapshot_json, updated_at=excluded.updated_at""",
                (engine.session_id, encode(exported["config"]), market_json,
                 encode(snapshot), created_at, now))
            event_cursor = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) FROM replay_events WHERE session_id=?",
                (engine.session_id,),
            ).fetchone()[0]
            connection.executemany(
                "INSERT OR IGNORE INTO replay_events VALUES (?, ?, ?, ?, ?)",
                [(engine.session_id, event["sequence"], event["date"], event["kind"], encode(event["payload"]))
                 for event in engine.events[event_cursor:]],
            )
            trade_cursor = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) FROM replay_trades WHERE session_id=?",
                (engine.session_id,),
            ).fetchone()[0]
            connection.executemany(
                "INSERT OR IGNORE INTO replay_trades VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(engine.session_id, sequence, trade["owner"], trade["ticker"], trade["date"],
                  trade["side"], encode(trade))
                 for sequence, trade in enumerate(engine.trades[trade_cursor:], start=trade_cursor + 1)],
            )

    def load(self, session_id: str) -> ReplayEngine:
        """Resume the latest transactionally saved state for one replay."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT config_json, market_json, snapshot_json FROM replay_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
            event_rows = connection.execute(
                "SELECT sequence, event_date, kind, payload_json FROM replay_events "
                "WHERE session_id=? ORDER BY sequence", (session_id,),
            ).fetchall()
            trade_rows = connection.execute(
                "SELECT payload_json FROM replay_trades WHERE session_id=? ORDER BY sequence", (session_id,),
            ).fetchall()
        if row is None:
            raise KeyError(f"Replay session {session_id!r} was not found.")
        config = ReplayConfig(**json.loads(row[0]))
        market = ReplayEngine._market_from_json(json.loads(row[1]))
        snapshot = json.loads(row[2])
        # Older snapshots embedded these arrays; the normalized journal is the
        # source of truth for current storage and supports legacy session rows.
        snapshot["events"] = [{"sequence": sequence, "date": event_date, "kind": kind,
                               "payload": json.loads(payload)}
                              for sequence, event_date, kind, payload in event_rows]
        snapshot["trades"] = [json.loads(payload) for (payload,) in trade_rows]
        return ReplayEngine._from_snapshot(market, config, snapshot, session_id=session_id, store=self)

    def replay_and_verify(self, session_id: str) -> tuple[ReplayEngine, bool]:
        """Re-run stored user commands against the frozen bars and compare state hashes."""
        resumed = self.load(session_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT config_json, market_json, snapshot_json FROM replay_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
        assert row is not None
        config = ReplayConfig(**json.loads(row[0]))
        market = ReplayEngine._market_from_json(json.loads(row[1]))
        saved_snapshot = json.loads(row[2])
        replayed = ReplayEngine(market, config, session_id=session_id, initialize=True)
        for command in saved_snapshot["commands"]:
            if command["type"] == "order":
                replayed.place_order(command["ticker"], command["side"], float(command["shares"]))
            elif command["type"] == "advance":
                replayed.advance(command["period"])
            else:
                raise ValueError(f"Unknown stored replay command: {command['type']}")
        return resumed, replayed.state_digest() == resumed.state_digest()

    def list_sessions(self) -> pd.DataFrame:
        """Summarize saved sessions without returning stored market rows."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT session_id, config_json, snapshot_json, updated_at "
                "FROM replay_sessions ORDER BY updated_at DESC"
            ).fetchall()
        output: list[dict[str, Any]] = []
        for session_id, config_json, snapshot_json, updated_at in rows:
            config, snapshot = json.loads(config_json), json.loads(snapshot_json)
            output.append({"session_id": session_id, "start_date": config["start_date"],
                "current_date": snapshot["current_date"], "initial_capital": config["initial_capital"],
                "updated_at": updated_at, "commands": len(snapshot["commands"])})
        return pd.DataFrame(output)
