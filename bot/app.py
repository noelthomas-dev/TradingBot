"""Main app: one APScheduler process running all three strategies as independent modules
sharing the risk manager, data layer and notifier."""
from __future__ import annotations

import logging
import signal
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

from alpaca.data.requests import OptionLatestQuoteRequest
from apscheduler.schedulers.background import BackgroundScheduler

from . import health
from .broker import Broker, fills_from_db, sync_fills
from .config import STRATEGY_NAMES, Config, setup_logging
from .context import Context
from .data.market import MarketData
from .db import DB
from .execution import SpreadExecutor
from .news_classifier import NewsClassifier
from .notifier import Notifier
from .pnl import STRATEGIES, attribute, fmt_money, holdings, mark_value, trade_counts
from .risk import Leg, RiskManager, parse_occ
from .strategies.qqq_momentum import QqqMomentum
from .strategies.vix_carry import VixCarry
from .strategies.vix_spike import VixSpike
from .timeutil import CT, MarketCalendar, now_ct, parse_hhmm

log = logging.getLogger("app")


def build_context(cfg: Config) -> Context:
    db = DB(cfg.path("db_path"))
    broker = Broker(cfg)
    hl = health.DataHealth(db, cfg["data"]["data_failure_alert_minutes"])
    data = MarketData(cfg, db, hl)
    cal = MarketCalendar(lambda s, e: _with_health(hl, "alpaca:calendar", broker.calendar, s, e))
    ctx = Context(cfg=cfg, db=db, broker=broker, data=data, risk=RiskManager(cfg, db),
                  notifier=Notifier(cfg.secrets), executor=SpreadExecutor(broker, cfg), calendar=cal,
                  classifier=NewsClassifier(cfg.secrets.anthropic_key, db, cfg.strat("vix_spike")["claude_model"],
                                            cfg.strat("vix_spike")["news_votes"]))
    ctx.health = hl
    return ctx


def _with_health(hl, source, fn, *a):
    try:
        out = fn(*a)
        hl.record(source, True)
        return out
    except Exception as e:
        hl.record(source, False, str(e))
        raise


# =========================================================================== P&L
class PnL:
    def __init__(self, ctx: Context):
        self.ctx = ctx

    def prices_for(self, symbols: set[str]) -> dict[str, float]:
        opts = [s for s in symbols if parse_occ(s)]
        stocks = [s for s in symbols if not parse_occ(s)]
        out = {}
        if opts:
            q = self.ctx.data.options.get_option_latest_quote(OptionLatestQuoteRequest(
                symbol_or_symbols=opts, feed=self.ctx.data.options_feed))
            for s, v in q.items():
                out[s] = (float(v.bid_price or 0) + float(v.ask_price or 0)) / 2
        for s in stocks:
            out[s] = self.ctx.data.latest_price(s)
        return out

    def current_marks(self) -> tuple[dict[str, float], dict]:
        hold = holdings(fills_from_db(self.ctx.db))
        syms = {s for h in hold.values() for s in h}
        prices = self.prices_for(syms) if syms else {}
        mult = {s: (100.0 if parse_occ(s) else 1.0) for s in syms}
        return mark_value(hold, prices, mult), hold

    def ensure_start_marks(self, day: date) -> None:
        """Start-of-day marks (pre-market quotes = prior close). If the bot starts mid-day
        it marks at current prices and logs that earlier intraday P&L is not attributed."""
        if self.ctx.db.query("SELECT 1 FROM marks WHERE day=?", (day.isoformat(),)):
            return
        marks, _ = self.current_marks()
        ts = now_ct().isoformat()
        for s in STRATEGIES:
            self.ctx.db.execute("INSERT OR REPLACE INTO marks VALUES (?,?,?,?)", (day.isoformat(), s, marks.get(s, 0.0), ts))
        self.ctx.db.journal("PNL", "start_marks", inputs=marks)

    def start_marks(self, day: date) -> dict[str, float]:
        return {r["strategy"]: r["value"] for r in self.ctx.db.query("SELECT * FROM marks WHERE day=?", (day.isoformat(),))}

    def today(self, day: date) -> tuple[dict[str, float], dict[str, int], dict[str, float], dict]:
        self.ensure_start_marks(day)
        fills = fills_from_db(self.ctx.db, day.isoformat())
        now_marks, hold = self.current_marks()
        return attribute(fills, now_marks, self.start_marks(day)), trade_counts(fills), now_marks, hold

    def month_to_date(self, day: date, now_marks: dict[str, float]) -> dict[str, float]:
        first = self.ctx.db.query("SELECT MIN(day) d FROM marks WHERE day >= ?", (day.replace(day=1).isoformat(),))
        d0 = first[0]["d"] if first and first[0]["d"] else day.isoformat()
        rows = self.ctx.db.query("SELECT client_order_id, symbol, side, qty, price, multiplier FROM fills WHERE day >= ?", (d0,))
        from .pnl import Fill
        fills = [Fill(r["client_order_id"], r["symbol"], r["side"], r["qty"], r["price"], r["multiplier"]) for r in rows]
        return attribute(fills, now_marks, self.start_marks(date.fromisoformat(d0)))


def open_positions_line(db: DB, qqq_shares: float) -> str:
    parts = []
    kinds = defaultdict(int)
    for r in db.open_spreads():
        kinds[r["kind"]] += 1
    names = {"credit_call": "VIX call spread", "debit_put": "VIX put spread", "debit_call": "VIX call debit spread"}
    for k, n in kinds.items():
        parts.append(f"{n} {names.get(k, k)}{'s' if n > 1 else ''}")
    if qqq_shares:
        parts.append(f"{'long' if qqq_shares > 0 else 'short'} {abs(qqq_shares):.0f} QQQ")
    return ", ".join(parts) if parts else "none"


def format_report(day: date, pnl: dict, mtd: dict, trades: dict, equity: float, open_line: str) -> str:
    lines = [f"📊 {day.strftime('%b')} {day.day} P&L"]
    for s in STRATEGIES:
        if trades.get(s, 0) == 0 and abs(pnl.get(s, 0)) < 0.005:
            lines.append(f"{STRATEGY_NAMES[s]}: $0.00 (no trades)")
        else:
            lines.append(f"{STRATEGY_NAMES[s]}: {fmt_money(pnl.get(s, 0))} (MTD {fmt_money(mtd.get(s, 0))})")
    lines.append(f"Total: {fmt_money(sum(pnl.values()))} | Equity: ${equity:,.0f}")
    lines.append(f"Open: {open_line}")
    return "\n".join(lines)


# =========================================================================== app
class App:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ctx = build_context(cfg)
        self.pnl = PnL(self.ctx)
        self.vixa, self.vixb, self.qqq = VixCarry(self.ctx), VixSpike(self.ctx), QqqMomentum(self.ctx)
        # one worker per strategy so a 3-minute spread order never blocks QQQ checks
        self.pools = {n: ThreadPoolExecutor(1, thread_name_prefix=n) for n in ("VIXA", "VIXB", "QQQ", "RISK")}
        self.busy: dict[str, bool] = defaultdict(bool)
        self.stop = threading.Event()
        self.sched = BackgroundScheduler(timezone=CT, job_defaults={"coalesce": True, "max_instances": 1,
                                                                    "misfire_grace_time": 30})

    # ------------------------------------------------------------------ helpers
    def submit(self, name: str, fn, *a):
        if self.busy[name]:
            return
        self.busy[name] = True

        def run():
            try:
                fn(*a)
            except Exception as e:
                log.exception("[%s] task failed", name)
                self.ctx.db.journal(name, "error", note=str(e)[:500])
            finally:
                self.busy[name] = False
        self.pools[name].submit(run)

    # ------------------------------------------------------------------ startup
    def reconcile(self) -> str:
        """Rebuild state from Alpaca positions and open orders. Never duplicates trades:
        stale working orders are cancelled and fills re-synced before anything else runs."""
        ctx = self.ctx
        lookback = 365 if not ctx.db.query("SELECT 1 FROM fills LIMIT 1") else 30
        ctx.db.set("fills_synced_until", None) if lookback == 365 else None
        sync_fills(ctx.broker, ctx.db, lookback)
        cancelled = 0
        for o in ctx.broker.open_orders():
            if any((o.client_order_id or "").startswith(p) for p in ("VIXA-", "VIXB-", "QQQ-")):
                ctx.broker.cancel(str(o.id))
                cancelled += 1
        if cancelled:
            time.sleep(3)
            sync_fills(ctx.broker, ctx.db, 2)

        positions = {p.symbol: float(p.qty) for p in ctx.broker.positions()}
        notes = []
        # ledger spreads whose legs are gone -> closed outside the bot (or expired)
        for r in ctx.db.open_spreads():
            lq, sq = positions.get(r["long_symbol"], 0), positions.get(r["short_symbol"], 0)
            if lq < r["qty"] or sq > -r["qty"]:
                ctx.db.close_spread(r["id"], None, None, status="reconciled_closed")
                notes.append(f"spread {r['id']} no longer at broker -> marked closed")
        # broker option positions not in the ledger -> pair into verticals by strategy
        covered = defaultdict(float)
        for r in ctx.db.open_spreads():
            covered[r["long_symbol"]] += r["qty"]
            covered[r["short_symbol"]] -= r["qty"]
        hold = holdings(fills_from_db(ctx.db))
        owner = {sym: s for s, h in hold.items() for sym in h}
        loose = {s: q - covered.get(s, 0) for s, q in positions.items() if parse_occ(s) and abs(q - covered.get(s, 0)) > 0}
        longs = [s for s, q in loose.items() if q > 0]
        for ls in longs:
            lp = parse_occ(ls)
            match = next((ss for ss, q in loose.items() if q < 0 and parse_occ(ss)[1:3] == lp[1:3]), None)
            if not match:
                continue
            qty = int(min(loose[ls], -loose[match]))
            strat = owner.get(ls) or owner.get(match) or "VIXA"
            kind = ("debit_put" if lp[3] > parse_occ(match)[3] else "credit_put") if lp[2] == "P" else \
                   ("credit_call" if lp[3] > parse_occ(match)[3] else "debit_call")
            pos = {p.symbol: p for p in ctx.broker.positions()}
            entry = abs(float(pos[ls].avg_entry_price) - float(pos[match].avg_entry_price))
            ctx.db.add_spread(strategy=strat, kind=kind, expiry=lp[1].isoformat(), long_symbol=ls, short_symbol=match,
                              qty=qty, entry_price=entry, width=abs(lp[3] - parse_occ(match)[3]),
                              opened_day=now_ct().date().isoformat(), meta={"reconstructed": True})
            loose[ls] -= qty
            loose[match] += qty
            notes.append(f"rebuilt {strat} spread {ls}/{match} x{qty}")
        orphan = [s for s, q in loose.items() if abs(q) > 0]
        if orphan:
            notes.append(f"UNPAIRED option positions (manual review needed): {orphan}")
        if any(not parse_occ(s) and s != self.cfg.strat('qqq_momentum')['symbol'] for s in positions):
            notes.append("non-strategy stock positions present (ignored)")
        summary = f"cancelled {cancelled} stale orders; " + ("; ".join(notes) if notes else "state consistent")
        ctx.db.journal("APP", "reconcile", inputs={"positions": positions}, note=summary)
        return summary

    # ------------------------------------------------------------------ jobs
    def minute_tick(self) -> None:
        ctx = self.ctx
        health.beat(ctx.db)
        now = now_ct()
        session = ctx.calendar.session(now.date())
        for src, err in ctx.health.failing_too_long():
            ctx.notifier.alert(f"Data source '{src}' failing for over {self.cfg['data']['data_failure_alert_minutes']} min: {err[:200]}")
        if session is None or not (session.open - timedelta(minutes=5) <= now <= session.close + timedelta(minutes=20)):
            return
        self.submit("RISK", self.risk_tick, now)
        if ctx.risk.kill_active:
            return
        # Strategy 3: checks at :00/:30 and the flatten
        self.submit("QQQ", self.qqq.on_minute, now)
        in_session = session.open <= now <= session.close
        if not in_session:
            return
        m = now.minute
        check = parse_hhmm(self.cfg.strat("vix_carry")["check_time"])
        if (now.hour, m) >= (check.hour, check.minute):
            self.submit("VIXA", self._vixa_cycle, now)
        if m % self.cfg.strat("vix_spike")["check_every_minutes"] == 0 and \
                now.time() >= parse_hhmm("09:00") and session.minutes_to_close(now) > 15:
            self.submit("VIXB", self._vixb_cycle, now)

    def _vixa_cycle(self, now: datetime) -> None:
        self.vixa.daily_check(now.date())   # idempotent per day
        if now.minute % self.cfg.strat("vix_carry")["exit_check_every_minutes"] == 0:
            self.vixa.manage(now.date())

    def _vixb_cycle(self, now: datetime) -> None:
        self.vixb.manage(now.date())
        self.vixb.check(now)

    def risk_tick(self, now: datetime) -> None:
        ctx = self.ctx
        sync_fills(ctx.broker, ctx.db)
        equity = ctx.broker.equity()
        ctx.db.execute("INSERT OR REPLACE INTO equity VALUES (?,?)", (now.isoformat(timespec="minutes"), equity))
        if ctx.risk.update_equity(equity):
            self.liquidate_all("kill switch")
            peak = ctx.risk.peak_equity()
            ctx.notifier.alert(f"KILL SWITCH FIRED: equity ${equity:,.0f} is {1 - equity / peak:.1%} below peak "
                               f"${peak:,.0f}. All positions closed, all strategies stopped. Restart by hand: "
                               f"python -m bot reset-kill-switch --confirm")
            return
        if now.minute % 5 == 0:
            day = now.date()
            pnl, _, _, _ = self.pnl.today(day)
            start_eq = ctx.db.get(f"start_equity:{day.isoformat()}") or equity
            for s in ctx.risk.check_daily_limits(pnl, start_eq, day):
                ctx.notifier.alert(f"{STRATEGY_NAMES[s]} hit its daily loss limit ({fmt_money(pnl[s])}). "
                                   f"New {s} trades blocked until tomorrow; open positions still managed.")

    def liquidate_all(self, reason: str) -> None:
        """Close everything. Spreads close as single multi-leg MARKET orders (never legging
        out into a naked short); then QQQ; then any leftover option legs, shorts first."""
        ctx = self.ctx
        for o in ctx.broker.open_orders():
            ctx.broker.cancel(str(o.id))
        time.sleep(2)
        for r in ctx.db.open_spreads():
            try:
                cid = ctx.client_order_id(r["strategy"], "kill")
                ctx.broker.submit_spread([Leg(r["long_symbol"], "sell"), Leg(r["short_symbol"], "buy")], r["qty"], None, cid)
                ctx.db.close_spread(r["id"], None, cid, status="closed_kill")
            except Exception as e:
                log.exception("kill: spread %s close failed", r["id"])
                ctx.notifier.alert(f"Kill switch could not close spread {r['id']}: {e}")
        time.sleep(5)
        positions = ctx.broker.positions()
        qsym = self.cfg.strat("qqq_momentum")["symbol"]
        for p in positions:
            if p.symbol == qsym and float(p.qty) != 0:
                q = float(p.qty)
                ctx.broker.submit_shares(qsym, "sell" if q > 0 else "buy", int(abs(q)), ctx.client_order_id("QQQ", "kill"))
        leftovers = sorted([p for p in positions if parse_occ(p.symbol)], key=lambda p: float(p.qty))  # shorts first
        for p in leftovers:
            try:
                ctx.broker.trading.close_position(p.symbol)
            except Exception as e:
                ctx.notifier.alert(f"Kill switch could not close {p.symbol}: {e}")
        ctx.db.journal("RISK", "liquidate_all", note=reason)

    def daily_prep(self) -> None:
        ctx = self.ctx
        today = now_ct().date()
        if not ctx.calendar.is_trading_day(today):
            return
        acct = ctx.broker.account()
        ctx.db.set(f"start_equity:{today.isoformat()}", float(acct.last_equity or acct.equity))
        self.pnl.ensure_start_marks(today)
        for sym in ("VIX", "VIX3M"):
            try:
                ctx.data.index_daily(sym, today - timedelta(days=60))
            except Exception as e:
                log.warning("daily index refresh %s failed: %s", sym, e)
        try:
            self.qqq.prepare(today)
        except Exception as e:
            log.exception("QQQ prep failed")
            ctx.notifier.alert(f"QQQ daily prep failed: {e}")

    def daily_report(self) -> str | None:
        ctx = self.ctx
        today = now_ct().date()
        if not ctx.calendar.is_trading_day(today):
            return None
        sync_fills(ctx.broker, ctx.db)
        pnl, trades, marks, _ = self.pnl.today(today)
        mtd = self.pnl.month_to_date(today, marks)
        for s in STRATEGIES:
            ctx.db.execute("INSERT OR REPLACE INTO daily_pnl VALUES (?,?,?,?)", (today.isoformat(), s, pnl[s], trades[s]))
        acct = ctx.account_state()
        text = format_report(today, pnl, mtd, trades, acct.equity, open_positions_line(ctx.db, acct.qqq_position_shares))
        ctx.notifier.send(text)
        ctx.db.journal("APP", "daily_report", inputs={"pnl": pnl, "mtd": mtd}, note=text)
        return text

    def status_text(self) -> str:
        ctx = self.ctx
        today = now_ct().date()
        acct = ctx.account_state()
        try:
            pnl, trades, _, _ = self.pnl.today(today)
        except Exception as e:
            pnl, trades = {s: 0.0 for s in STRATEGIES}, {}
            log.warning("status pnl failed: %s", e)
        lines = [f"Equity: ${acct.equity:,.2f}  (peak ${ctx.risk.peak_equity():,.0f})"]
        flags = []
        if ctx.risk.kill_active:
            flags.append("KILL SWITCH ACTIVE")
        if ctx.risk.paused:
            flags.append("PAUSED")
        for s in STRATEGIES:
            if ctx.risk.daily_blocked(s, today):
                flags.append(f"{s} daily-limit blocked")
        if ctx.risk.news_blocked(today):
            flags.append("VIXA news-blocked")
        lines.append("Flags: " + (", ".join(flags) if flags else "none"))
        lines.append("Today's P&L:")
        for s in STRATEGIES:
            lines.append(f"  {STRATEGY_NAMES[s]}: {fmt_money(pnl.get(s, 0))}")
        lines.append("Positions:")
        pos = ctx.broker.positions()
        if not pos:
            lines.append("  none")
        for p in pos:
            lines.append(f"  {p.symbol}: {float(p.qty):g} @ {float(p.avg_entry_price):.2f} "
                         f"(uPL {fmt_money(float(p.unrealized_pl or 0))})")
        return "\n".join(lines)

    def cmd_pause(self) -> str:
        self.ctx.risk.set_paused(True)
        return "⏸ Paused: no new entries for any strategy. Open positions are still managed (exits, stops, 14:58 flatten)."

    def cmd_resume(self) -> str:
        self.ctx.risk.set_paused(False)
        extra = " (kill switch is still active; that needs the CLI reset)" if self.ctx.risk.kill_active else ""
        return "▶️ Resumed: new entries allowed." + extra

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        ctx = self.ctx
        summary = self.reconcile()
        today = now_ct().date()
        if ctx.calendar.is_trading_day(today) and not ctx.db.get(f"start_equity:{today.isoformat()}"):
            self.daily_prep()
        health.beat(ctx.db)
        ctx.notifier.alert(f"Bot (re)started. Paper account equity ${ctx.broker.equity():,.0f}. Reconcile: {summary}"
                           + (" — KILL SWITCH IS ACTIVE" if ctx.risk.kill_active else ""))
        rep = parse_hhmm(self.cfg["report"]["time"])
        self.sched.add_job(self.minute_tick, "cron", day_of_week="mon-fri", second=5, id="tick")
        self.sched.add_job(lambda: health.beat(ctx.db), "interval", minutes=1, id="heartbeat")
        self.sched.add_job(self.daily_prep, "cron", day_of_week="mon-fri", hour=7, minute=45, id="prep")
        self.sched.add_job(self.daily_report, "cron", day_of_week="mon-fri", hour=rep.hour, minute=rep.minute, id="report")
        self.sched.start()
        ctx.notifier.start_command_listener({"/status": self.status_text, "/pause": self.cmd_pause,
                                             "/resume": self.cmd_resume}, self.stop)
        signal.signal(signal.SIGTERM, lambda *_: self.stop.set())
        signal.signal(signal.SIGINT, lambda *_: self.stop.set())
        log.info("scheduler running")
        while not self.stop.is_set():
            self.stop.wait(5)
        log.info("shutting down")
        self.sched.shutdown(wait=False)
        for p in self.pools.values():
            p.shutdown(wait=True, cancel_futures=True)
