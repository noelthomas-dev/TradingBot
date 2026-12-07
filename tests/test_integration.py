"""End-to-end paths with a fake broker + fake data: VIX carry entry -> take-profit exit,
QQQ check -> entry -> flatten, P&L report, and kill-switch liquidation."""
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import bot.context as context_mod
import bot.strategies.vix_common as vc_mod
import bot.app as app_mod
from bot.analytics import OptionQuote, black76, implied_forward
from bot.context import Context
from bot.execution import SpreadExecutor
from bot.risk import RiskManager, parse_occ
from bot.timeutil import CT, ET, MarketCalendar

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=CT)   # Tuesday


class FakeCalendarRow(SimpleNamespace):
    pass


def cal_fetch(start, end):
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(FakeCalendarRow(date=d, open=datetime(d.year, d.month, d.day, 9, 30),
                                       close=datetime(d.year, d.month, d.day, 16, 0)))
        d += timedelta(days=1)
    return out


class FakeBroker:
    def __init__(self):
        self.orders, self.pos, self.n = {}, {}, 0
        self.trading = SimpleNamespace(close_position=lambda s: self.pos.pop(s, None))

    def account(self):
        return SimpleNamespace(equity=100_000.0, buying_power=200_000.0, last_equity=100_000.0)

    def equity(self):
        return 100_000.0

    def positions(self):
        return [SimpleNamespace(symbol=s, qty=q, avg_entry_price=1.0, unrealized_pl=0.0) for s, q in self.pos.items() if q]

    def open_orders(self):
        return []

    def _fill_legs(self, legs, qty, price_map):
        out = []
        for l in legs:
            self.pos[l.symbol] = self.pos.get(l.symbol, 0) + (qty if l.side == "buy" else -qty)
            out.append(SimpleNamespace(symbol=l.symbol, side=l.side, filled_avg_price=price_map.get(l.symbol, 1.0),
                                       ratio_qty=1, filled_qty=qty))
        return out

    def submit_spread(self, legs, qty, limit, cid):
        self.n += 1
        oid = f"o{self.n}"
        mids = {q.symbol: q.mid for q in self.data.vix_chain(NOW.date())} if self.data else {}
        legs_f = self._fill_legs(legs, qty, mids)
        self.orders[oid] = SimpleNamespace(id=oid, status="filled", filled_qty=qty, filled_avg_price=limit,
                                           legs=legs_f, client_order_id=cid, order_class="mleg")
        return self.orders[oid]

    def replace_price(self, *a):
        raise AssertionError("should fill at mid")

    def submit_shares(self, symbol, side, qty, cid):
        self.n += 1
        oid = f"o{self.n}"
        self.pos[symbol] = self.pos.get(symbol, 0) + (qty if side == "buy" else -qty)
        self.orders[oid] = SimpleNamespace(id=oid, status="filled", filled_qty=qty, filled_avg_price=500.0,
                                           legs=None, client_order_id=cid)
        return self.orders[oid]

    def get_order(self, oid):
        return self.orders[oid]

    def cancel(self, oid):
        pass

    leg_prices: dict = {}
    data = None


def chain(F, today=NOW.date(), vol=0.8, hs=0.005):
    out = []
    exps = [today + timedelta(days=d) for d in (8, 15, 22, 29, 36, 43, 71)]
    for e in exps:
        T = (e - today).days / 365
        for k in range(10, 41):
            for typ in "CP":
                p = black76(F + (e - today).days * 0.02, k, T, vol, typ)
                out.append(OptionQuote(f"VIX{e:%y%m%d}{typ}{k * 1000:08d}", e, float(k), typ,
                                       max(round(p - hs, 2), 0.0), max(round(p + hs, 2), 0.05)))
    return out


class FakeData:
    def __init__(self):
        self.F = 17.0
        self.vix, self.vix3m = 15.0, 17.5
        self.options = None

    def vix_chain(self, today, a=0, b=70):
        return chain(self.F, today)

    def futures_curve(self, ch):
        by = {}
        for q in ch:
            by.setdefault(q.expiry, []).append(q)
        return {e: implied_forward(qs)[0] for e, qs in by.items() if implied_forward(qs)}

    def index_latest(self, s):
        return self.vix if s == "VIX" else self.vix3m

    def bars(self, symbol, tf, start, end=None):
        start = pd.Timestamp(start).tz_convert(CT) if pd.Timestamp(start).tzinfo else pd.Timestamp(start, tz=CT)
        end = pd.Timestamp(end).tz_convert(CT) if end is not None and pd.Timestamp(end).tzinfo else (
            pd.Timestamp(end, tz=CT) if end is not None else pd.Timestamp(NOW))
        rows = []
        for d in pd.bdate_range(start.date(), end.date()):
            if tf == "1Day":
                rows.append((pd.Timestamp(d, tz=CT), 500.0 + (d.day % 3), 501, 499, 500.0 + (d.day % 3), 1e6))
                continue
            o = pd.Timestamp(d.date(), tz=CT) + pd.Timedelta(hours=8, minutes=30)
            for i in range(390):
                ts = o + pd.Timedelta(minutes=i)
                if not (start <= ts < end):
                    continue
                px = 500 * (1 + 0.0004 * np.sin(i / 20)) if d.date() != NOW.date() else 500 + 0.03 * i  # trend today
                rows.append((ts, px, px + 0.05, px - 0.05, px, 1000.0))
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")
        return df

    def latest_price(self, s):
        return 501.0


class FakeNotifier:
    def __init__(self):
        self.msgs = []

    def send(self, t, alert=False):
        self.msgs.append(("🚨 " if alert else "") + t)
        return True

    def alert(self, t):
        return self.send(t, True)


@pytest.fixture
def ctx(cfg, db, monkeypatch):
    for mod in (context_mod, vc_mod, app_mod):
        monkeypatch.setattr(mod, "now_ct", lambda: NOW)
    broker = FakeBroker()
    broker.data = FakeData()
    c = Context(cfg=cfg, db=db, broker=broker, data=broker.data, risk=RiskManager(cfg, db),
                notifier=FakeNotifier(), executor=SpreadExecutor(broker, cfg, sleep=lambda s: None, clock=lambda: 0),
                calendar=MarketCalendar(cal_fetch))
    return c


def test_vix_carry_entry_and_take_profit(ctx, monkeypatch):
    from bot.strategies.vix_carry import VixCarry
    s = VixCarry(ctx)
    ctx.broker.leg_prices = {}
    s.daily_check(NOW.date())
    spreads = ctx.db.open_spreads("VIXA")
    assert len(spreads) == 1, [dict(r) for r in ctx.db.query("SELECT action, note FROM journal")]
    sp = spreads[0]
    assert sp["kind"] == "credit_call"
    assert parse_occ(sp["short_symbol"])[3] < parse_occ(sp["long_symbol"])[3]
    assert 20 <= (date.fromisoformat(sp["expiry"]) - NOW.date()).days <= 45
    # risk: qty * max loss <= 2% equity
    assert sp["qty"] * (sp["width"] - sp["entry_price"]) * 100 <= 2_000 + 1e-6
    # second call the same day does nothing (restart-safe)
    s.daily_check(NOW.date())
    assert len(ctx.db.open_spreads("VIXA")) == 1
    # VIX futures collapse -> spread decays -> take profit
    ctx.data.F = 13.0
    s.manage(NOW.date())
    assert len(ctx.db.open_spreads("VIXA")) == 0
    assert any(r["note"] == "take_profit" for r in ctx.db.query("SELECT note FROM journal WHERE action='exit'"))
    # never naked: positions net to zero after close
    assert all(q == 0 for q in ctx.broker.pos.values())


def test_vix_carry_no_trade_in_backwardation(ctx):
    from bot.strategies.vix_carry import VixCarry
    ctx.data.vix, ctx.data.vix3m = 25.0, 23.0
    VixCarry(ctx).daily_check(NOW.date())
    assert not ctx.db.open_spreads("VIXA")


def test_ratio_exit_closes_bearish_spread(ctx):
    from bot.strategies.vix_carry import VixCarry
    s = VixCarry(ctx)
    s.daily_check(NOW.date())
    assert ctx.db.open_spreads("VIXA")
    ctx.data.vix, ctx.data.vix3m = 24.0, 22.0       # ratio > 1.0
    s.manage(NOW.date())
    assert not ctx.db.open_spreads("VIXA")


def test_qqq_trend_day_goes_long_then_flattens(ctx, monkeypatch):
    from bot.strategies.qqq_momentum import QqqMomentum
    q = QqqMomentum(ctx)
    q.events = set()
    t = datetime(2026, 12, 8, 10, 0, tzinfo=CT)
    q.on_minute(t)
    assert ctx.broker.pos.get("QQQ", 0) > 0, [dict(r) for r in ctx.db.query("SELECT action, signals, note FROM journal")][-3:]
    q.on_minute(datetime(2026, 12, 8, 14, 58, 5, tzinfo=CT))
    assert ctx.broker.pos.get("QQQ", 0) == 0


def test_report_and_kill_switch(ctx, cfg, monkeypatch):
    from bot.strategies.vix_carry import VixCarry
    from bot.broker import sync_fills
    VixCarry(ctx).daily_check(NOW.date())
    # store the fake broker's fills the way sync_fills would
    rows = []
    from bot.broker import order_fills
    for o in ctx.broker.orders.values():
        for i, f in enumerate(order_fills(o)):
            rows.append((f"{o.id}:{i}", o.id, f.client_order_id, "VIXA", f.symbol, f.side, f.qty, f.price, f.multiplier,
                         NOW.isoformat(), NOW.date().isoformat()))
    ctx.db.executemany("INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    app = app_mod.App.__new__(app_mod.App)
    app.cfg, app.ctx = cfg, ctx
    app.pnl = app_mod.PnL(ctx)
    monkeypatch.setattr(app.pnl, "prices_for", lambda syms: {s: 1.0 for s in syms})
    monkeypatch.setattr(app_mod, "sync_fills", lambda *a, **k: 0)
    text = app.daily_report()
    assert text.startswith("📊 Dec 8 P&L") and "VIX Carry:" in text and "Open: 1 VIX call spread" in text
    # kill switch: liquidation closes the spread as one multi-leg order
    monkeypatch.setattr(app_mod.time, "sleep", lambda s: None)
    app.liquidate_all("test")
    assert not ctx.db.open_spreads()
    assert all(q == 0 for q in ctx.broker.pos.values())
