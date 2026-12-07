"""VIX spread execution: one multi-leg limit order at the mid, repriced every 20 seconds by
10% of the mid->natural distance toward the worse side, cancelled after 3 minutes.
Skips the trade if the bid-ask gap is wider than 15% of the mid."""
from __future__ import annotations

import logging
import time as _time
from dataclasses import dataclass

from .analytics import NetQuote, OptionQuote, net_quote, reprice_path
from .risk import Leg

log = logging.getLogger("exec")


@dataclass
class ExecResult:
    status: str                 # filled | partial | unfilled | skipped | error
    filled_qty: int = 0
    avg_price: float | None = None   # net, Alpaca sign (debit +, credit -)
    order_id: str | None = None
    client_order_id: str | None = None
    note: str = ""
    quote: NetQuote | None = None


def spread_too_wide(nq: NetQuote, max_pct: float) -> bool:
    return nq.gap_pct_of_mid > max_pct


class SpreadExecutor:
    def __init__(self, broker, cfg, sleep=_time.sleep, clock=_time.monotonic):
        self.broker, self.ex = broker, cfg["execution"]
        self.sleep, self.clock = sleep, clock

    def execute(self, legs: list[tuple[OptionQuote, str]], qty: int, client_order_id: str,
                check_width: bool = True) -> ExecResult:
        nq = net_quote(legs)
        if check_width and spread_too_wide(nq, self.ex["max_spread_pct_of_mid"]):
            return ExecResult("skipped", note=f"bid-ask gap {nq.gap_pct_of_mid:.0%} of mid > "
                                              f"{self.ex['max_spread_pct_of_mid']:.0%}", quote=nq)
        steps = int(self.ex["cancel_after_seconds"] // self.ex["reprice_every_seconds"])
        prices = reprice_path(nq, self.ex["reprice_step_fraction"], steps, tick=0.01)
        order_legs = [Leg(q.symbol, side) for q, side in legs]
        try:
            order = self.broker.submit_spread(order_legs, qty, prices[0], client_order_id)
        except Exception as e:
            return ExecResult("error", note=f"submit failed: {e}", client_order_id=client_order_id, quote=nq)
        oid, cid = str(order.id), client_order_id
        start, step = self.clock(), 0
        deadline = start + self.ex["cancel_after_seconds"]
        while True:
            self.sleep(self.ex["reprice_every_seconds"])
            o = self.broker.get_order(oid)
            st = getattr(o.status, "value", o.status)
            if st == "filled":
                return self._result("filled", o, oid, cid, nq)
            if st in ("canceled", "expired", "rejected"):
                return self._result("partial" if float(o.filled_qty or 0) > 0 else "unfilled", o, oid, cid, nq,
                                    note=f"order {st}")
            if self.clock() >= deadline:
                break
            step += 1
            if step < len(prices) and st not in ("pending_replace", "pending_new", "accepted"):
                try:
                    new_cid = f"{client_order_id}-r{step}"[:48]
                    o2 = self.broker.replace_price(oid, prices[step], new_cid)
                    oid, cid = str(o2.id), new_cid
                    log.info("repriced %s -> %.2f", cid, prices[step])
                except Exception as e:  # filled in between, or replace not allowed
                    log.warning("replace failed (%s); keeping order", e)
        self.broker.cancel(oid)
        self.sleep(2)
        o = self.broker.get_order(oid)
        st = getattr(o.status, "value", o.status)
        filled = float(o.filled_qty or 0)
        if st == "filled":
            return self._result("filled", o, oid, cid, nq)
        return self._result("partial" if filled > 0 else "unfilled", o, oid, cid, nq, note="timed out after 3 min")

    @staticmethod
    def _result(status, o, oid, cid, nq, note=""):
        from .broker import net_fill_price
        avg = net_fill_price(o) if float(o.filled_qty or 0) > 0 else None
        return ExecResult(status, int(float(o.filled_qty or 0)), avg, oid, cid, note, nq)
