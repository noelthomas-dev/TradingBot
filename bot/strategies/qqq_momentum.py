"""Strategy 3 — QQQ intraday momentum, "Noise Area" (tag QQQ-).
Zarattini, Aziz & Barbon, "Beat the Market" (2024). Flat by the close every day."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..analytics import daily_vol, noise_boundaries, noise_sigma, noise_signal, qqq_shares, vwap
from ..config import ROOT
from ..risk import OrderIntent
from ..timeutil import CT, flatten_time, parse_hhmm

log = logging.getLogger("QQQ")


def minute_matrix(bars: pd.DataFrame, sessions: dict[date, datetime], n_minutes: int = 390):
    """bars: 1-min bars indexed by CT timestamp (bar start). Returns (days, opens, closes[n_days, n_min])."""
    days, opens, rows = [], [], []
    for d, g in bars.groupby(bars.index.date):
        if d not in sessions:
            continue
        idx = ((g.index - sessions[d]).total_seconds() // 60).astype(int)
        m = (idx >= 0) & (idx < n_minutes)
        if m.sum() == 0:
            continue
        row = np.full(n_minutes, np.nan)
        row[idx[m]] = g["close"].values[m]
        days.append(d)
        opens.append(float(g["open"].values[m][0]))
        rows.append(row)
    return days, np.array(opens), np.array(rows) if rows else np.empty((0, n_minutes))


def load_event_days(path: Path) -> set[date]:
    if not path.exists():
        return set()
    raw = yaml.safe_load(path.read_text()) or {}
    out = set()
    for k in ("fomc", "cpi"):
        for d in raw.get(k) or []:
            out.add(d if isinstance(d, date) else date.fromisoformat(str(d)))
    return out


def is_check_minute(now: datetime, session, scfg: dict) -> bool:
    """:00 and :30 (every check_every_minutes), from first_check, before flatten time."""
    first = parse_hhmm(scfg["first_check"])
    if now.time().replace(second=0, microsecond=0) < first:
        return False
    if now >= flatten_time(session, scfg["flatten_time"]):
        return False
    return now.minute % scfg["check_every_minutes"] == 0


class QqqMomentum:
    name = "QQQ"

    def __init__(self, ctx):
        self.ctx = ctx
        self.scfg = ctx.cfg.strat("qqq_momentum")
        self.sym = self.scfg["symbol"]
        self.sigma: np.ndarray | None = None
        self.prev_close: float | None = None
        self.vol: float | None = None
        self.prepared_for: date | None = None
        self.events = load_event_days(ROOT / self.scfg["event_calendar_file"])
        self.checks_done: set[str] = set()

    # ------------------------------------------------------------ daily prep
    def prepare(self, today: date) -> None:
        cal = self.ctx.calendar
        lb = self.scfg["lookback_days"]
        start_day = today
        for _ in range(lb + 3):
            start_day = cal.prev_trading_day(start_day)
        sessions = {d: cal.session(d).open for d in cal.trading_days(start_day, today - timedelta(days=1))}
        bars = self.ctx.data.bars(self.sym, "1Min", datetime.combine(start_day, datetime.min.time(), CT),
                                  datetime.combine(today, datetime.min.time(), CT))
        days, opens, closes = minute_matrix(bars, sessions)
        if len(days) < lb:
            raise RuntimeError(f"only {len(days)} days of minute bars; need {lb}")
        self.sigma = noise_sigma(opens, closes, lb)
        dbars = self.ctx.data.bars(self.sym, "1Day", datetime.combine(today - timedelta(days=45), datetime.min.time(), CT),
                                   datetime.combine(today, datetime.min.time(), CT))
        dcl = dbars[dbars.index.date < today]["close"].values
        self.prev_close = float(dcl[-1])
        self.vol = daily_vol(dcl, self.scfg["vol_lookback_days"])
        self.prepared_for = today
        self.checks_done = set()
        self.ctx.db.journal(self.name, "daily_prep", signals={"prev_close": self.prev_close, "vol14": self.vol,
                                                              "sigma_at_30m": float(self.sigma[29])})

    # ------------------------------------------------------------ intraday
    def position(self) -> float:
        for p in self.ctx.broker.positions():
            if p.symbol == self.sym:
                return float(p.qty)
        return 0.0

    def on_minute(self, now: datetime) -> None:
        if not self.scfg["enabled"] and self.position() == 0:
            return
        session = self.ctx.calendar.session(now.date())
        if session is None or now < session.open:
            return
        if now >= flatten_time(session, self.scfg["flatten_time"]):
            self.flatten("eod")
            return
        if not is_check_minute(now, session, self.scfg):
            return
        key = now.strftime("%H:%M")
        if key in self.checks_done:
            return
        self.checks_done.add(key)
        if self.prepared_for != now.date():
            self.prepare(now.date())
        first_key = parse_hhmm(self.scfg["first_check"]).strftime("%H:%M")
        if key == first_key and now.date() in self.events and self.scfg["skip_first_check_on_event_days"]:
            self.ctx.db.journal(self.name, "skip", note="event day: first check skipped")
            return
        self.check(now, session)

    def check(self, now: datetime, session) -> None:
        bars = self.ctx.data.bars(self.sym, "1Min", session.open, now)
        bars = bars[bars.index < now.replace(second=0, microsecond=0)]
        if bars.empty:
            return
        i = int((bars.index[-1] - session.open).total_seconds() // 60)
        today_open = float(bars["open"].iloc[0])
        price = float(bars["close"].iloc[-1])
        typical = (bars["high"] + bars["low"] + bars["close"]) / 3
        vw = vwap(typical.values, bars["volume"].values)
        upper, lower = noise_boundaries(today_open, self.prev_close, self.sigma)
        ub, lb = float(upper[i]), float(lower[i])
        pos = self.position()
        sign = int(np.sign(pos))
        target = noise_signal(sign, price, ub, lb, vw)
        sig = {"price": price, "upper": ub, "lower": lb, "vwap": vw, "open": today_open,
               "prev_close": self.prev_close, "sigma": float(self.sigma[i]), "pos": pos, "target": target}
        self.ctx.db.journal(self.name, "check", signals=sig)
        if target == sign:
            return
        if sign != 0:
            self._order("exit", "sell" if pos > 0 else "buy", abs(pos), price, sig)
        if target != 0:
            acct = self.ctx.account_state(now)
            ratio = self.ctx.vix_ratio_today(now.date())
            halve = ratio is not None and ratio > self.scfg["halve_when_ratio_above"]
            qty = qqq_shares(acct.equity, price, self.vol, self.scfg["target_daily_vol"],
                             self.scfg["max_leverage"], halve, acct.buying_power)
            sig |= {"qty": qty, "halved": halve, "vix_ratio": ratio, "vol14": self.vol}
            if qty > 0:
                self._order("entry", "buy" if target > 0 else "sell", qty, price, sig)

    def _order(self, action: str, side: str, qty: float, price: float, sig: dict) -> None:
        ctx = self.ctx
        intent = OrderIntent(self.name, action, symbol=self.sym, side=side, qty=qty, price=price)
        if not ctx.risk.approve(intent, ctx.account_state()):
            return
        cid = ctx.client_order_id(self.name, action)
        o = ctx.broker.submit_shares(self.sym, side, int(qty), cid)
        filled = self._wait_fill(str(o.id))
        ctx.db.journal(self.name, action, signals=sig, orders={"order_id": str(o.id), "client_order_id": cid},
                       fills={"qty": float(filled.filled_qty or 0),
                              "price": float(filled.filled_avg_price) if filled.filled_avg_price else None})

    def _wait_fill(self, oid: str, timeout: int = 30):
        import time
        o = None
        for _ in range(timeout):
            o = self.ctx.broker.get_order(oid)
            if getattr(o.status, "value", o.status) in ("filled", "canceled", "rejected", "expired"):
                return o
            time.sleep(1)
        return o

    def flatten(self, reason: str) -> None:
        pos = self.position()
        for o in self.ctx.broker.open_orders():
            if (o.client_order_id or "").startswith("QQQ-"):
                self.ctx.broker.cancel(str(o.id))
        if pos != 0:
            self._order("exit", "sell" if pos > 0 else "buy", abs(pos), 0.0, {"reason": reason})
