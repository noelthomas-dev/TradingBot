from datetime import date
from types import SimpleNamespace

import pytest

from bot.analytics import OptionQuote
from bot.app import format_report, open_positions_line
from bot.config import Secrets
from bot.execution import SpreadExecutor
from bot.notifier import Notifier

EXP = date(2027, 1, 13)
L = OptionQuote("VIX270113C00028000", EXP, 28, "C", 0.46, 0.50)
S = OptionQuote("VIX270113C00024000", EXP, 24, "C", 1.02, 1.05)   # gap 0.07 = 12.6% of mid


class FakeBroker:
    def __init__(self, fill_after_replaces=None):
        self.submitted, self.replaced, self.cancelled = [], [], []
        self.fill_after = fill_after_replaces
        self.status = "new"

    def submit_spread(self, legs, qty, limit, cid):
        self.submitted.append((legs, qty, limit, cid))
        return SimpleNamespace(id="o0")

    def replace_price(self, oid, price, cid):
        self.replaced.append((price, cid))
        if self.fill_after is not None and len(self.replaced) >= self.fill_after:
            self.status = "filled"
        return SimpleNamespace(id=f"o{len(self.replaced)}")

    def get_order(self, oid):
        legs = [SimpleNamespace(symbol=L.symbol, side="buy", filled_avg_price=0.48, ratio_qty=1),
                SimpleNamespace(symbol=S.symbol, side="sell", filled_avg_price=1.02, ratio_qty=1)]
        filled = self.status == "filled"
        return SimpleNamespace(status=self.status, filled_qty=3 if filled else 0,
                               filled_avg_price=-0.54 if filled else None, legs=legs)

    def cancel(self, oid):
        self.cancelled.append(oid)
        self.status = "canceled"


def make_exec(broker, cfg):
    t = {"now": 0.0}
    def sleep(s):
        t["now"] += s
    return SpreadExecutor(broker, cfg, sleep=sleep, clock=lambda: t["now"])


def test_executor_starts_at_mid_walks_and_fills(cfg):
    b = FakeBroker(fill_after_replaces=2)
    res = make_exec(b, cfg).execute([(L, "buy"), (S, "sell")], 3, "VIXA-x-entry-1")
    assert b.submitted[0][2] == pytest.approx(-0.56, abs=0.006)   # mid credit (0.48 - 1.035)
    assert [p for p, _ in b.replaced] == sorted(p for p, _ in b.replaced)   # moving toward worse side
    assert all(cid.startswith("VIXA-") for _, cid in b.replaced)            # tag kept on replaces
    assert res.status == "filled" and res.filled_qty == 3
    assert res.avg_price == pytest.approx(0.48 - 1.02)


def test_executor_cancels_after_3_minutes(cfg):
    b = FakeBroker(fill_after_replaces=None)
    res = make_exec(b, cfg).execute([(L, "buy"), (S, "sell")], 3, "VIXA-x-entry-2")
    assert res.status == "unfilled"
    assert b.cancelled
    assert len(b.replaced) <= 9


def test_executor_skips_wide_markets(cfg):
    wide_l = OptionQuote(L.symbol, EXP, 28, "C", 0.10, 0.60)
    b = FakeBroker()
    res = make_exec(b, cfg).execute([(wide_l, "buy"), (S, "sell")], 1, "VIXA-x")
    assert res.status == "skipped" and not b.submitted


# ------------------------------------------------------------- telegram
class FakeHTTP:
    def __init__(self):
        self.sent = []

    def post(self, url, json, timeout):
        self.sent.append(json)
        return SimpleNamespace(status_code=200, content=b"x", json=lambda: {"ok": True, "result": {}})


def test_commands_only_from_configured_chat():
    http = FakeHTTP()
    n = Notifier(Secrets(telegram_token="t" * 10, telegram_chat_id="42"), session=http)
    handlers = {"/status": lambda: "STATUS", "/pause": lambda: "PAUSED"}
    assert n.handle_update({"message": {"chat": {"id": 999}, "text": "/pause"}}, handlers) is None
    assert http.sent == []
    assert n.handle_update({"message": {"chat": {"id": 42}, "text": "/status"}}, handlers) == "STATUS"
    assert n.handle_update({"message": {"chat": {"id": 42}, "text": "/pause@mybot"}}, handlers) == "PAUSED"


def test_alert_prefix():
    http = FakeHTTP()
    n = Notifier(Secrets(telegram_token="t" * 10, telegram_chat_id="42"), session=http)
    n.alert("kill switch")
    assert http.sent[-1]["text"].startswith("🚨")


def test_telegram_failure_falls_back_to_email(monkeypatch):
    class Boom:
        def post(self, *a, **k):
            raise ConnectionError("down")
    n = Notifier(Secrets(telegram_token="t" * 10, telegram_chat_id="42"), session=Boom())
    called = {}
    monkeypatch.setattr(n, "email", lambda subj, body: called.setdefault("email", (subj, body)) or True)
    assert n.send("📊 report")
    assert called["email"][1] == "📊 report"


# ------------------------------------------------------------- report
def test_report_format():
    text = format_report(date(2026, 12, 8), {"VIXA": 42.10, "VIXB": 0.0, "QQQ": -31.20},
                         {"VIXA": 180.55, "VIXB": 0.0, "QQQ": 95.00}, {"VIXA": 1, "VIXB": 0, "QQQ": 4},
                         100_410, "1 VIX call spread")
    assert text == ("📊 Dec 8 P&L\n"
                    "VIX Carry: +$42.10 (MTD +$180.55)\n"
                    "VIX Spike: $0.00 (no trades)\n"
                    "QQQ Momentum: -$31.20 (MTD +$95.00)\n"
                    "Total: +$10.90 | Equity: $100,410\n"
                    "Open: 1 VIX call spread")


def test_open_positions_line(db):
    db.add_spread(strategy="VIXA", kind="credit_call", expiry="2027-01-13", long_symbol="a", short_symbol="b",
                  qty=2, entry_price=1.0, width=4, opened_day="2026-12-08")
    assert open_positions_line(db, 0) == "1 VIX call spread"
    assert open_positions_line(db, -120) == "1 VIX call spread, short 120 QQQ"
