"""Thin Alpaca wrapper. Paper endpoint is enforced here as well as at config load."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, OrderType, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (GetCalendarRequest, GetOrdersRequest, LimitOrderRequest,
                                     MarketOrderRequest, OptionLegRequest, ReplaceOrderRequest)

from .config import PAPER_URL, Config, assert_paper
from .db import DB
from .pnl import Fill, strategy_of
from .risk import Leg, parse_occ

log = logging.getLogger("broker")

# "replaced" is excluded: Alpaca carries any partial fill over to the replacement order.
TERMINAL = {"filled", "canceled", "expired", "rejected", "done_for_day"}


def _v(x):
    """Enum or str -> str."""
    return getattr(x, "value", x)


class Broker:
    def __init__(self, cfg: Config):
        assert_paper(cfg.secrets.alpaca_base_url)
        self.cfg = cfg
        self.trading = TradingClient(cfg.secrets.alpaca_key, cfg.secrets.alpaca_secret, paper=True)
        base = str(_v(getattr(self.trading, "_base_url", PAPER_URL)))
        assert_paper(base)

    # ---------------------------------------------------------------- account
    def account(self):
        return self.trading.get_account()

    def equity(self) -> float:
        return float(self.account().equity)

    def positions(self):
        return self.trading.get_all_positions()

    def open_orders(self):
        return self.trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True, limit=500))

    def calendar(self, start: date, end: date):
        return self.trading.get_calendar(GetCalendarRequest(start=start, end=end))

    def clock(self):
        return self.trading.get_clock()

    # ---------------------------------------------------------------- orders
    def submit_spread(self, legs: list[Leg], qty: int, limit_price: float | None, client_order_id: str):
        """Multi-leg order. Alpaca convention: limit_price > 0 is a net debit, < 0 a net credit.
        limit_price None -> market (used only for emergency liquidation)."""
        leg_reqs = [OptionLegRequest(symbol=l.symbol, ratio_qty=l.ratio,
                                     side=OrderSide.BUY if l.side == "buy" else OrderSide.SELL)
                    for l in legs]
        if limit_price is None:
            req = MarketOrderRequest(qty=qty, order_class=OrderClass.MLEG, time_in_force=TimeInForce.DAY,
                                     legs=leg_reqs, client_order_id=client_order_id)
        else:
            req = LimitOrderRequest(qty=qty, order_class=OrderClass.MLEG, time_in_force=TimeInForce.DAY,
                                    legs=leg_reqs, limit_price=round(limit_price, 2),
                                    client_order_id=client_order_id)
        o = self.trading.submit_order(req)
        log.info("submitted spread %s qty=%s limit=%s -> %s", client_order_id, qty, limit_price, o.id)
        return o

    def replace_price(self, order_id: str, limit_price: float, client_order_id: str):
        return self.trading.replace_order_by_id(order_id, ReplaceOrderRequest(
            limit_price=round(limit_price, 2), client_order_id=client_order_id))

    def submit_shares(self, symbol: str, side: str, qty: int, client_order_id: str):
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                                 time_in_force=TimeInForce.DAY, client_order_id=client_order_id)
        o = self.trading.submit_order(req)
        log.info("submitted %s %s %s (%s) -> %s", side, qty, symbol, client_order_id, o.id)
        return o

    def get_order(self, order_id: str):
        return self.trading.get_order_by_id(order_id)

    def cancel(self, order_id: str) -> None:
        try:
            self.trading.cancel_order_by_id(order_id)
        except Exception as e:  # already filled/canceled
            log.info("cancel %s: %s", order_id, e)

    def closed_orders_since(self, after: datetime):
        out, until = [], None
        while True:
            req = GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=after, until=until,
                                   nested=True, limit=500, direction="desc")
            batch = self.trading.get_orders(req)
            out.extend(batch)
            if len(batch) < 500:
                return out
            until = batch[-1].submitted_at


def order_fills(order) -> list[Fill]:
    """Fills from one (possibly multi-leg) order, attributed to the parent's client_order_id."""
    cid = order.client_order_id
    if strategy_of(cid) is None:
        return []
    legs = order.legs or []
    out = []
    if _v(order.order_class) == "mleg" and legs:
        for leg in legs:
            q = float(leg.filled_qty or 0)
            if q > 0 and leg.filled_avg_price is not None:
                mult = 100.0 if parse_occ(leg.symbol) else 1.0
                out.append(Fill(cid, leg.symbol, _v(leg.side), q, float(leg.filled_avg_price), mult))
    else:
        q = float(order.filled_qty or 0)
        if q > 0 and order.filled_avg_price is not None:
            mult = 100.0 if parse_occ(order.symbol or "") else 1.0
            out.append(Fill(cid, order.symbol, _v(order.side), q, float(order.filled_avg_price), mult))
    return out


def sync_fills(broker: Broker, db: DB, lookback_days: int = 5) -> int:
    """Pull closed orders and store their fills (idempotent: keyed by order id + leg)."""
    last = db.get("fills_synced_until")
    after = datetime.fromisoformat(last) - timedelta(hours=1) if last else \
        datetime.now(timezone.utc) - timedelta(days=lookback_days)
    n = 0
    rows = []
    for o in broker.closed_orders_since(after):
        if _v(o.status) not in TERMINAL:
            continue
        ts = (o.filled_at or o.updated_at or o.submitted_at)
        day = ts.astimezone(_ct()).date().isoformat() if ts else None
        for i, f in enumerate(order_fills(o)):
            rows.append((f"{o.id}:{i}:{f.symbol}", str(o.id), f.client_order_id, strategy_of(f.client_order_id),
                         f.symbol, f.side, f.qty, f.price, f.multiplier, ts.isoformat() if ts else None, day))
            n += 1
    db.executemany("INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.set("fills_synced_until", datetime.now(timezone.utc).isoformat())
    return n


def _ct():
    from .timeutil import CT
    return CT


def fills_from_db(db: DB, day: str | None = None) -> list[Fill]:
    sql = "SELECT client_order_id, symbol, side, qty, price, multiplier FROM fills"
    rows = db.query(sql + " WHERE day=?", (day,)) if day else db.query(sql)
    return [Fill(r["client_order_id"], r["symbol"], r["side"], r["qty"], r["price"], r["multiplier"]) for r in rows]


def net_fill_price(order) -> float | None:
    """Per-spread net price from leg fills, Alpaca sign (debit +, credit -)."""
    legs = order.legs or []
    if not legs:
        return float(order.filled_avg_price) if order.filled_avg_price is not None else None
    total = 0.0
    for leg in legs:
        if leg.filled_avg_price is None:
            return float(order.filled_avg_price) if order.filled_avg_price is not None else None
        px = float(leg.filled_avg_price) * float(getattr(leg, "ratio_qty", None) or 1)
        total += px if _v(leg.side) == "buy" else -px
    return round(total, 4)
