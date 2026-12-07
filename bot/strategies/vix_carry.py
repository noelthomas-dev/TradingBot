"""Strategy 1 — VIX carry (tag VIXA-). Daily at 10:00 CT."""
from __future__ import annotations

import logging
from datetime import date

from ..analytics import (carry_signals, front_expiry, select_call_credit_spread, select_call_debit_spread,
                         select_put_debit_spread)
from .vix_common import SpreadBook, pick_expiry

log = logging.getLogger("VIXA")


def carry_entry_decision(sig: dict, scfg: dict) -> str | None:
    """Returns 'bearish', 'bullish' (backwardation call spread) or None."""
    if sig["ratio"] > scfg["exit_ratio_above"]:
        return "bullish" if scfg["backwardation_call_spread"]["enabled"] else None
    if sig["basis"] > scfg["basis_min"] and sig["ratio"] < scfg["ratio_max"] and sig["vix"] < scfg["vix_max"]:
        return "bearish"
    return None


class VixCarry:
    name = "VIXA"

    def __init__(self, ctx):
        self.ctx = ctx
        self.scfg = ctx.cfg.strat("vix_carry")
        self.book = SpreadBook(ctx, self.name, self.scfg)

    def signals(self, today: date):
        chain = self.ctx.data.vix_chain(today, 0, 70)
        curve = self.ctx.data.futures_curve(chain)
        fexp = front_expiry(curve.keys(), today, self.scfg["front_min_days"])
        if fexp is None:
            raise RuntimeError("no VIX expiration >= 15 days in the options chain")
        vix, vix3m = self.ctx.data.index_latest("VIX"), self.ctx.data.index_latest("VIX3M")
        sig = carry_signals(curve[fexp], vix, vix3m) | {"front_expiry": fexp.isoformat(),
                                                         "curve": {k.isoformat(): round(v, 3) for k, v in curve.items()}}
        self.ctx.db.set("vix_ratio", {"day": today.isoformat(), "ratio": sig["ratio"], "source": "VIXA"})
        return sig, chain, curve

    def daily_check(self, today: date) -> None:
        if not self.scfg["enabled"]:
            return
        key = f"done:VIXA:{today.isoformat()}"
        if self.ctx.db.get(key):
            return  # already evaluated today (restart-safe: never duplicate the daily entry)
        sig, chain, curve = self.signals(today)
        decision = carry_entry_decision(sig, self.scfg)
        self.ctx.db.journal(self.name, "daily_signal", signals=sig, note=f"decision={decision}")
        self.ctx.db.set(key, True)
        if decision is None:
            return
        exp = pick_expiry(curve.keys(), today, self.scfg["dte_min"], self.scfg["dte_max"])
        if exp is None:
            self.ctx.db.journal(self.name, "skip", signals=sig, note="no expiry in 20-45 days with a forward")
            return
        # Strikes are chosen relative to the implied future (never spot VIX).
        F = curve[exp]
        T = max((exp - today).days, 1) / 365
        qs = [q for q in chain if q.expiry == exp]
        w = (self.scfg["width_min"], self.scfg["width_max"])
        if decision == "bullish":
            bc = self.scfg["backwardation_call_spread"]
            pick = select_call_debit_spread(qs, F, T, bc["long_delta"], *w)
            risk = bc["risk_per_trade"]
        elif self.scfg["mode"] == "debit_put":
            pick = select_put_debit_spread(qs, F, T, self.scfg["debit_long_delta"], *w)
            risk = self.scfg["risk_per_trade"]
        else:
            pick = select_call_credit_spread(qs, F, T, self.scfg["short_delta_min"], self.scfg["short_delta_max"], *w,
                                            tolerance=self.scfg.get("delta_tolerance", 0.05))
            risk = self.scfg["risk_per_trade"]
        if pick is None:
            self.ctx.db.journal(self.name, "skip", signals=sig, note="no strikes matched the delta/width rules")
            return
        self.book.open(pick, risk, sig | {"expiry": exp.isoformat(), "F_expiry": F})

    def manage(self, today: date) -> None:
        if not self.ctx.db.open_spreads(self.name):
            return
        chain = self.ctx.data.vix_chain(today, 0, 70)
        ratio = self.ctx.vix_ratio_today(today)
        try:  # refresh the ratio intraday for the ratio > 1.0 exit
            ratio = self.ctx.data.index_latest("VIX") / self.ctx.data.index_latest("VIX3M")
        except Exception as e:
            log.warning("intraday ratio unavailable (%s); using %s", e, ratio)
        self.book.manage_exits(chain, today, ratio)
