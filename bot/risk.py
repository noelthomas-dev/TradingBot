"""Shared risk manager. Every strategy must call `approve()` before submitting any order.

Entries are blocked by: kill switch, global /pause, strategy disabled, the strategy's daily
loss limit, ONGOING-news block (VIX carry), session windows, per-trade risk, open-spread
caps, leverage and buying power. Risk-reducing exits are always allowed, but every
option order must be a complete vertical spread, so nothing can ever be left naked."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime

from .db import DB, utcnow
from .timeutil import Session, flatten_time

log = logging.getLogger("risk")

OCC_RE = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


def parse_occ(symbol: str) -> tuple[str, date, str, float] | None:
    m = OCC_RE.match(symbol or "")
    if not m:
        return None
    root, ymd, typ, k = m.groups()
    return root, date(2000 + int(ymd[:2]), int(ymd[2:4]), int(ymd[4:])), typ, int(k) / 1000


VIX_ROOTS = {"VIX", "VIXW"}


@dataclass
class Leg:
    symbol: str
    side: str            # buy | sell
    ratio: int = 1


@dataclass
class OrderIntent:
    strategy: str                     # VIXA | VIXB | QQQ
    action: str                       # entry | exit
    legs: list[Leg] = field(default_factory=list)   # option spreads
    qty: float = 0                    # spreads or shares
    symbol: str | None = None         # shares
    side: str | None = None           # shares: buy | sell
    price: float | None = None        # est. price per share / net spread price (points)
    max_loss: float = 0.0             # dollars at risk for entries

    @property
    def is_spread(self) -> bool:
        return bool(self.legs)


@dataclass
class Decision:
    ok: bool
    reason: str = "ok"

    def __bool__(self):
        return self.ok


@dataclass
class AccountState:
    equity: float
    buying_power: float
    now: datetime
    session: Session | None
    open_spreads: dict[str, int] = field(default_factory=dict)   # strategy -> count
    qqq_position_shares: float = 0.0


class RiskManager:
    def __init__(self, cfg, db: DB):
        self.cfg = cfg
        self.db = db

    # ------------------------------------------------------------------ state
    @property
    def kill_active(self) -> bool:
        return bool((self.db.get("kill_switch") or {}).get("active"))

    @property
    def paused(self) -> bool:
        return bool(self.db.get("paused", False))

    def set_paused(self, v: bool) -> None:
        self.db.set("paused", bool(v))
        self.db.journal("RISK", "pause" if v else "resume")

    def peak_equity(self) -> float:
        return float(self.db.get("peak_equity", 0.0) or 0.0)

    def update_equity(self, equity: float) -> bool:
        """Track peak; return True exactly once when the kill switch newly fires."""
        peak = max(self.peak_equity(), equity)
        self.db.set("peak_equity", peak)
        if self.kill_active:
            return False
        dd = 1 - equity / peak if peak > 0 else 0.0
        if dd >= self.cfg["risk"]["kill_switch_drawdown"] - 1e-12:
            self.db.set("kill_switch", {"active": True, "fired_at": utcnow(), "equity": equity,
                                        "peak": peak, "drawdown": dd})
            self.db.journal("RISK", "kill_switch_fired", inputs={"equity": equity, "peak": peak, "drawdown": dd})
            log.critical("KILL SWITCH: equity %.2f is %.1f%% below peak %.2f", equity, dd * 100, peak)
            return True
        return False

    def reset_kill_switch(self, equity: float) -> None:
        """Manual restart only (CLI + --confirm). Peak resets to current equity."""
        self.db.set("kill_switch", {"active": False, "reset_at": utcnow()})
        self.db.set("peak_equity", equity)
        self.db.journal("RISK", "kill_switch_reset", inputs={"equity": equity})

    def daily_blocked(self, strategy: str, day: date) -> bool:
        return bool(self.db.get(f"daily_block:{day.isoformat()}:{strategy}", False))

    def check_daily_limits(self, pnl_today: dict[str, float], start_equity: float, day: date) -> list[str]:
        """Block strategies whose P&L today breaches their limit; return newly blocked ones."""
        newly = []
        for strat, limit in self.cfg["risk"]["daily_loss_limits"].items():
            pnl = pnl_today.get(strat, 0.0)
            if pnl <= -limit * start_equity and not self.daily_blocked(strat, day):
                self.db.set(f"daily_block:{day.isoformat()}:{strat}", True)
                self.db.journal(strat, "daily_loss_limit", inputs={"pnl": pnl, "limit": limit,
                                                                    "start_equity": start_equity})
                newly.append(strat)
        return newly

    def news_blocked(self, day: date) -> bool:
        return bool(self.db.get(f"news_block:{day.isoformat()}", False))

    def set_news_block(self, day: date, info: dict) -> None:
        self.db.set(f"news_block:{day.isoformat()}", info or True)

    # ------------------------------------------------------------------ checks
    @staticmethod
    def validate_vertical(legs: list[Leg]) -> Decision:
        """Exactly two legs, same root/expiry/type, one long one short, 1:1. A vertical
        submitted as one multi-leg order always has its short leg covered."""
        if len(legs) != 2:
            return Decision(False, "option orders must be 2-leg vertical spreads")
        parsed = [parse_occ(l.symbol) for l in legs]
        if any(p is None for p in parsed):
            return Decision(False, "unparseable option symbol")
        (r1, e1, t1, k1), (r2, e2, t2, k2) = parsed
        if not (r1 in VIX_ROOTS and r2 in VIX_ROOTS):
            return Decision(False, "VIX options only")
        if (r1, e1, t1) != (r2, e2, t2):
            return Decision(False, "legs must share root, expiry and type")
        if k1 == k2:
            return Decision(False, "legs must have different strikes")
        if sorted(l.side for l in legs) != ["buy", "sell"]:
            return Decision(False, "need exactly one long and one short leg (no naked options)")
        if any(l.ratio != 1 for l in legs):
            return Decision(False, "legs must be 1:1")
        return Decision(True)

    def approve(self, intent: OrderIntent, acct: AccountState) -> Decision:
        d = self._approve(intent, acct)
        self.db.journal(intent.strategy, f"risk_{'ok' if d.ok else 'reject'}",
                        inputs={"intent": intent.__dict__ | {"legs": [l.__dict__ for l in intent.legs]},
                                "equity": acct.equity, "buying_power": acct.buying_power},
                        note=d.reason)
        if not d.ok:
            log.info("[%s] %s rejected: %s", intent.strategy, intent.action, d.reason)
        return d

    def _approve(self, it: OrderIntent, a: AccountState) -> Decision:
        scfg_name = {"VIXA": "vix_carry", "VIXB": "vix_spike", "QQQ": "qqq_momentum"}.get(it.strategy)
        if scfg_name is None:
            return Decision(False, f"unknown strategy {it.strategy}")

        # Structure first: applies to entries AND exits.
        if it.strategy in ("VIXA", "VIXB"):
            if not it.is_spread:
                return Decision(False, "VIX strategies trade defined-risk vertical spreads only")
            v = self.validate_vertical(it.legs)
            if not v:
                return v
            if it.qty <= 0 or int(it.qty) != it.qty:
                return Decision(False, "spread qty must be a positive integer")
        else:
            if it.is_spread or it.symbol != self.cfg.strat("qqq_momentum")["symbol"]:
                return Decision(False, "QQQ strategy trades QQQ shares only")
            if it.qty <= 0 or it.side not in ("buy", "sell"):
                return Decision(False, "bad share order")

        if it.action == "exit":
            return Decision(True, "exit (risk-reducing) allowed")
        if it.action != "entry":
            return Decision(False, "action must be entry or exit")

        # ---- entries only ----
        if self.kill_active:
            return Decision(False, "kill switch active")
        if self.paused:
            return Decision(False, "paused via /pause")
        scfg = self.cfg.strat(scfg_name)
        if not scfg.get("enabled", False):
            return Decision(False, "strategy disabled in config")
        if a.session is None:
            return Decision(False, "market closed")
        today = a.session.day
        if self.daily_blocked(it.strategy, today):
            return Decision(False, "daily loss limit hit")
        if a.equity <= 0:
            return Decision(False, "no equity")

        if it.strategy in ("VIXA", "VIXB"):
            ex = self.cfg["execution"]
            if a.session.minutes_since_open(a.now) < ex["no_entry_first_minutes"]:
                return Decision(False, "no entries in the first 15 minutes")
            if a.session.minutes_to_close(a.now) < ex["no_entry_last_minutes"]:
                return Decision(False, "no entries in the last 15 minutes")
            if it.strategy == "VIXA" and self.news_blocked(today):
                return Decision(False, "news check said ONGOING today")
            risk_frac = scfg["risk_per_trade"]
            if it.strategy == "VIXA" and self._is_bullish_call_debit(it):
                risk_frac = scfg["backwardation_call_spread"]["risk_per_trade"]
            if it.max_loss <= 0:
                return Decision(False, "max loss must be computed")
            if it.max_loss > a.equity * risk_frac * 1.0001:
                return Decision(False, f"risk ${it.max_loss:,.0f} exceeds {risk_frac:.1%} of equity")
            if it.strategy == "VIXA":
                if a.open_spreads.get("VIXA", 0) >= scfg["max_open_spreads"]:
                    return Decision(False, "max open spreads reached")
            # expiry window and never through settlement
            exp = parse_occ(it.legs[0].symbol)[1]
            dte = (exp - today).days
            if not (scfg["dte_min"] <= dte <= scfg["dte_max"]):
                return Decision(False, f"expiry {dte}d outside {scfg['dte_min']}-{scfg['dte_max']}d")
        else:
            flatten_at = flatten_time(a.session, scfg["flatten_time"])
            if a.now >= flatten_at:
                return Decision(False, "past the QQQ flatten time")
            price = it.price or 0
            notional = abs(it.qty * price + a.qqq_position_shares * price)
            if notional > scfg["max_leverage"] * a.equity * 1.0001:
                return Decision(False, "exceeds 2x leverage cap")
            if it.qty * price > a.buying_power:
                return Decision(False, "insufficient buying power")
        return Decision(True)

    @staticmethod
    def _is_bullish_call_debit(it: OrderIntent) -> bool:
        p = {l.side: parse_occ(l.symbol) for l in it.legs}
        return p["buy"][2] == "C" and p["buy"][3] < p["sell"][3]
