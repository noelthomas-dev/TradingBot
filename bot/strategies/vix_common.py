"""Shared VIX spread plumbing for Strategies 1 and 2: open, mark, and exit vertical spreads."""
from __future__ import annotations

import json
import logging
from datetime import date

from ..analytics import OptionQuote, SpreadPick, net_quote, spread_exit_reason, spread_max_loss, spread_qty
from ..risk import Leg, OrderIntent, parse_occ
from ..timeutil import now_ct

log = logging.getLogger("vix")

BEARISH = {"credit_call", "debit_put"}


def pick_expiry(expiries, today: date, dte_min: int, dte_max: int) -> date | None:
    cands = sorted(e for e in set(expiries) if dte_min <= (e - today).days <= dte_max)
    if not cands:
        return None
    mid = (dte_min + dte_max) / 2
    return min(cands, key=lambda e: abs((e - today).days - mid))


class SpreadBook:
    def __init__(self, ctx, strategy: str, scfg: dict):
        self.ctx, self.strategy, self.scfg = ctx, strategy, scfg

    # ------------------------------------------------------------ entry
    def open(self, pick: SpreadPick, risk_frac: float, signals: dict, news: dict | None = None) -> bool:
        ctx = self.ctx
        legs = pick.legs
        nq = net_quote(legs)
        est_price = abs(nq.mid)
        max_loss_pts = spread_max_loss(pick.kind, est_price, pick.width)
        acct = ctx.account_state()
        qty = spread_qty(acct.equity, risk_frac, max_loss_pts)
        intent = OrderIntent(self.strategy, "entry", [Leg(q.symbol, side) for q, side in legs], qty=qty,
                             price=est_price, max_loss=qty * max_loss_pts * 100)
        record = {"kind": pick.kind, "buy": pick.buy.symbol, "sell": pick.sell.symbol, "width": pick.width,
                  "net_mid": nq.mid, "natural": nq.natural, "gap_pct": nq.gap_pct_of_mid, "qty": qty,
                  "short_delta": pick.short_delta, "long_delta": pick.long_delta}
        if qty < 1:
            ctx.db.journal(self.strategy, "skip", signals=signals, inputs=record, note="size rounds to 0 spreads")
            return False
        if ctx.has_open_orders(self.strategy):
            ctx.db.journal(self.strategy, "skip", signals=signals, inputs=record, note="order already working")
            return False
        d = ctx.risk.approve(intent, acct)
        if not d:
            ctx.db.journal(self.strategy, "skip", signals=signals, inputs=record, note=f"risk: {d.reason}")
            return False
        cid = ctx.client_order_id(self.strategy, "entry")
        res = ctx.executor.execute(legs, qty, cid, check_width=True)
        ctx.db.journal(self.strategy, f"entry_{res.status}", signals=signals, inputs=record, news=news,
                       orders={"client_order_id": res.client_order_id, "order_id": res.order_id},
                       fills={"qty": res.filled_qty, "net_price": res.avg_price}, note=res.note)
        if res.filled_qty > 0 and res.avg_price is not None:
            exp = pick.buy.expiry
            ctx.db.add_spread(strategy=self.strategy, kind=pick.kind, expiry=exp.isoformat(),
                              long_symbol=pick.buy.symbol, short_symbol=pick.sell.symbol, qty=res.filled_qty,
                              entry_price=abs(res.avg_price), width=pick.width,
                              opened_day=now_ct().date().isoformat(), entry_client_id=cid,
                              meta={"signals": signals})
            ctx.notifier.send(f"{self.strategy}: opened {res.filled_qty}x {pick.kind.replace('_', ' ')} "
                              f"{pick.buy.symbol}/{pick.sell.symbol} @ {abs(res.avg_price):.2f}")
            return True
        return False

    # ------------------------------------------------------------ marks / exits
    @staticmethod
    def value_now(row, quotes: dict[str, OptionQuote]) -> float | None:
        """Credit: cost to close (short.mid - long.mid). Debit: value (long.mid - short.mid)."""
        lq, sq = quotes.get(row["long_symbol"]), quotes.get(row["short_symbol"])
        if not lq or not sq:
            return None
        v = sq.mid - lq.mid if row["kind"].startswith("credit") else lq.mid - sq.mid
        return max(v, 0.0)

    def exit_reason(self, row, value: float | None, today: date, ratio: float | None) -> str | None:
        exp = date.fromisoformat(row["expiry"])
        if today >= self.ctx.calendar.last_exit_day(exp):
            return "monday_before_expiry"
        if "max_hold_trading_days" in self.scfg:
            opened = date.fromisoformat(row["opened_day"])
            if today >= self.ctx.calendar.add_trading_days(opened, self.scfg["max_hold_trading_days"]):
                return "time_limit"
        if (self.scfg.get("exit_on_ratio", True) and ratio is not None and row["kind"] in BEARISH
                and ratio > self.scfg["exit_ratio_above"]):
            return "ratio_above_1"
        if value is None:
            return None
        return spread_exit_reason(row["kind"], row["entry_price"], row["width"], value,
                                  self.scfg["take_profit_frac"], self.scfg.get("credit_stop_mult", 1.0),
                                  self.scfg["debit_stop_frac"])

    def manage_exits(self, chain: list[OptionQuote], today: date, ratio: float | None) -> None:
        quotes = {q.symbol: q for q in chain}
        for row in self.ctx.db.open_spreads(self.strategy):
            value = self.value_now(row, quotes)
            reason = self.exit_reason(row, value, today, ratio)
            if reason:
                self.close(row, quotes, reason, value)

    def close(self, row, quotes: dict[str, OptionQuote], reason: str, value: float | None = None,
              force_market: bool = False) -> bool:
        """Close as ONE multi-leg order (sell the long, buy back the short) so no leg is
        ever left naked. Mandatory exits escalate to a market multi-leg order."""
        ctx = self.ctx
        legs_q = [(quotes.get(row["long_symbol"]), "sell"), (quotes.get(row["short_symbol"]), "buy")]
        legs = [Leg(row["long_symbol"], "sell"), Leg(row["short_symbol"], "buy")]
        intent = OrderIntent(self.strategy, "exit", legs, qty=row["qty"])
        if not ctx.risk.approve(intent, ctx.account_state()):
            return False
        mandatory = force_market or reason in ("monday_before_expiry", "kill_switch", "time_limit")
        cid = ctx.client_order_id(self.strategy, "exit")
        res = None
        if not force_market and all(q for q, _ in legs_q):
            res = ctx.executor.execute(legs_q, row["qty"], cid, check_width=False)
        if (res is None or res.filled_qty < row["qty"]) and mandatory:
            remaining = row["qty"] - (res.filled_qty if res else 0)
            mcid = ctx.client_order_id(self.strategy, "exitmkt")
            try:
                o = ctx.broker.submit_spread(legs, remaining, None, mcid)
                ctx.db.journal(self.strategy, "exit_market_submitted", orders={"order_id": str(o.id), "cid": mcid},
                               note=reason)
                filled_all = True
            except Exception as e:
                ctx.notifier.alert(f"{self.strategy}: could not close spread {row['id']} ({reason}): {e}")
                return False
        else:
            filled_all = res is not None and res.filled_qty >= row["qty"]
        ctx.db.journal(self.strategy, "exit", inputs=dict(row), signals={"value_now": value},
                       fills={"net_price": res.avg_price if res else None, "qty": res.filled_qty if res else 0},
                       note=reason)
        if filled_all:
            ctx.db.close_spread(row["id"], abs(res.avg_price) if res and res.avg_price else None, cid)
            ctx.notifier.send(f"{self.strategy}: closed spread {row['long_symbol']}/{row['short_symbol']} ({reason})")
        elif res and res.filled_qty > 0:
            ctx.db.execute("UPDATE spreads SET qty=? WHERE id=?", (row["qty"] - res.filled_qty, row["id"]))
        return filled_all
