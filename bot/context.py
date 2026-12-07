"""Shared services handed to every strategy."""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from datetime import date, datetime

from .config import STRATEGY_PREFIX, Config
from .db import DB
from .risk import AccountState, RiskManager
from .timeutil import MarketCalendar, Session, now_ct

log = logging.getLogger("ctx")


@dataclass
class Context:
    cfg: Config
    db: DB
    broker: object
    data: object
    risk: RiskManager
    notifier: object
    executor: object
    calendar: MarketCalendar
    classifier: object = None

    def client_order_id(self, strategy: str, action: str) -> str:
        """Unique, readable, tagged id, e.g. VIXA-20261208-entry-3."""
        d = now_ct().strftime("%Y%m%d")
        key = f"seq:{strategy}:{d}"
        n = int(self.db.get(key, 0)) + 1
        self.db.set(key, n)
        return f"{STRATEGY_PREFIX[strategy]}{d}-{action}-{n}"

    def account_state(self, now: datetime | None = None) -> AccountState:
        now = now or now_ct()
        acct = self.broker.account()
        open_spreads = {}
        for row in self.db.open_spreads():
            open_spreads[row["strategy"]] = open_spreads.get(row["strategy"], 0) + 1
        qqq = 0.0
        sym = self.cfg.strat("qqq_momentum")["symbol"]
        for p in self.broker.positions():
            if p.symbol == sym:
                qqq = float(p.qty)
        return AccountState(equity=float(acct.equity), buying_power=float(acct.buying_power), now=now,
                            session=self.calendar.session(now.date()), open_spreads=open_spreads,
                            qqq_position_shares=qqq)

    def vix_ratio_today(self, day: date) -> float | None:
        v = self.db.get("vix_ratio") or {}
        if v.get("day") == day.isoformat():
            return v.get("ratio")
        try:
            r = self.data.index_latest("VIX") / self.data.index_latest("VIX3M")
            self.db.set("vix_ratio", {"day": day.isoformat(), "ratio": r, "source": "spot"})
            return r
        except Exception as e:
            log.warning("could not compute VIX/VIX3M: %s", e)
            return None

    def has_open_orders(self, strategy: str) -> bool:
        prefix = STRATEGY_PREFIX[strategy]
        return any((o.client_order_id or "").startswith(prefix) for o in self.broker.open_orders())
