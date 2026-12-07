"""SQLite storage: market data, trade journal, fills, spread ledger, bot state."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS bars (
  symbol TEXT, timeframe TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL,
  volume REAL, vwap REAL, PRIMARY KEY (symbol, timeframe, ts));
CREATE TABLE IF NOT EXISTS index_daily (
  symbol TEXT, day TEXT, open REAL, high REAL, low REAL, close REAL, source TEXT,
  PRIMARY KEY (symbol, day));
CREATE TABLE IF NOT EXISTS index_intraday (
  symbol TEXT, ts TEXT, price REAL, source TEXT, PRIMARY KEY (symbol, ts));
CREATE TABLE IF NOT EXISTS option_quotes (
  ts TEXT, symbol TEXT, expiry TEXT, strike REAL, type TEXT, bid REAL, ask REAL, iv REAL);
CREATE INDEX IF NOT EXISTS ix_oq ON option_quotes (ts, expiry);
CREATE TABLE IF NOT EXISTS implied_futures (ts TEXT, expiry TEXT, strike REAL, forward REAL);
CREATE TABLE IF NOT EXISTS news (
  id TEXT PRIMARY KEY, ts TEXT, headline TEXT, summary TEXT, source TEXT, symbols TEXT);
CREATE TABLE IF NOT EXISTS journal (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, strategy TEXT, action TEXT,
  inputs TEXT, signals TEXT, news TEXT, orders TEXT, fills TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS news_votes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, vote INTEGER, label TEXT,
  confidence REAL, reason TEXT, raw TEXT);
CREATE TABLE IF NOT EXISTS fills (
  fill_key TEXT PRIMARY KEY, order_id TEXT, client_order_id TEXT, strategy TEXT,
  symbol TEXT, side TEXT, qty REAL, price REAL, multiplier REAL, ts TEXT, day TEXT);
CREATE TABLE IF NOT EXISTS spreads (
  id INTEGER PRIMARY KEY AUTOINCREMENT, strategy TEXT, kind TEXT, expiry TEXT,
  long_symbol TEXT, short_symbol TEXT, qty INTEGER, entry_price REAL, width REAL,
  opened_at TEXT, opened_day TEXT, status TEXT, closed_at TEXT, exit_price REAL,
  entry_client_id TEXT, exit_client_id TEXT, meta TEXT);
CREATE TABLE IF NOT EXISTS marks (day TEXT, strategy TEXT, value REAL, ts TEXT,
  PRIMARY KEY (day, strategy));
CREATE TABLE IF NOT EXISTS equity (ts TEXT PRIMARY KEY, equity REAL);
CREATE TABLE IF NOT EXISTS daily_pnl (day TEXT, strategy TEXT, pnl REAL, trades INTEGER,
  PRIMARY KEY (day, strategy));
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: str | Path):
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # ---- generic ----
    def execute(self, sql: str, params: Iterable = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.conn.execute(sql, tuple(params))
            self.conn.commit()
            return cur

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        if not rows:
            return
        with self.lock:
            self.conn.executemany(sql, rows)
            self.conn.commit()

    def query(self, sql: str, params: Iterable = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, tuple(params)).fetchall()

    # ---- key/value state ----
    def set(self, key: str, value: Any) -> None:
        self.execute("INSERT OR REPLACE INTO kv VALUES (?,?,?)", (key, json.dumps(value), utcnow()))

    def get(self, key: str, default: Any = None) -> Any:
        rows = self.query("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def get_with_time(self, key: str) -> tuple[Any, str | None]:
        rows = self.query("SELECT value, updated FROM kv WHERE key=?", (key,))
        return (json.loads(rows[0]["value"]), rows[0]["updated"]) if rows else (None, None)

    # ---- journal ----
    def journal(self, strategy: str, action: str, inputs=None, signals=None, news=None,
                orders=None, fills=None, note: str = "") -> int:
        j = lambda x: json.dumps(x, default=str) if x is not None else None
        cur = self.execute(
            "INSERT INTO journal (ts, strategy, action, inputs, signals, news, orders, fills, note) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (utcnow(), strategy, action, j(inputs), j(signals), j(news), j(orders), j(fills), note))
        return cur.lastrowid

    # ---- spreads ledger ----
    def open_spreads(self, strategy: str | None = None) -> list[sqlite3.Row]:
        if strategy:
            return self.query("SELECT * FROM spreads WHERE status='open' AND strategy=?", (strategy,))
        return self.query("SELECT * FROM spreads WHERE status='open'")

    def add_spread(self, **kw) -> int:
        kw.setdefault("status", "open")
        kw.setdefault("opened_at", utcnow())
        kw["meta"] = json.dumps(kw.get("meta") or {}, default=str)
        cols = ",".join(kw)
        cur = self.execute(f"INSERT INTO spreads ({cols}) VALUES ({','.join('?' * len(kw))})", kw.values())
        return cur.lastrowid

    def close_spread(self, spread_id: int, exit_price: float | None, exit_client_id: str | None,
                     status: str = "closed") -> None:
        self.execute("UPDATE spreads SET status=?, closed_at=?, exit_price=?, exit_client_id=? WHERE id=?",
                     (status, utcnow(), exit_price, exit_client_id, spread_id))
