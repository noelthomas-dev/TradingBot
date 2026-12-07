"""Strategy 2 — VIX spike fade (tag VIXB-). Event-driven, checked every 5 minutes."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

from ..analytics import select_put_debit_spread, spike_confirmed, spike_triggered
from .vix_common import SpreadBook, pick_expiry

log = logging.getLogger("VIXB")


class VixSpike:
    name = "VIXB"

    def __init__(self, ctx):
        self.ctx = ctx
        self.scfg = ctx.cfg.strat("vix_spike")
        self.book = SpreadBook(ctx, self.name, self.scfg)

    def check(self, now: datetime) -> None:
        if not self.scfg["enabled"]:
            return
        today = now.date()
        db = self.ctx.db
        if db.get(f"entered:VIXB:{today.isoformat()}") or db.open_spreads(self.name):
            return
        news = db.get(f"news:VIXB:{today.isoformat()}")
        if news and not news["proceed"]:
            return  # already judged ONGOING / not unanimous today

        daily = self.ctx.data.index_daily("VIX", today - timedelta(days=60))
        hist = daily[daily.index < today]["close"]
        if len(hist) < self.scfg["zscore_lookback"]:
            return
        intra = self.ctx.data.index_intraday("VIX")
        vix_now, vix_high = float(intra["price"].iloc[-1]), float(intra["high"].max())
        trig, tsig = spike_triggered(vix_now, float(hist.iloc[-1]), hist.iloc[-self.scfg["zscore_lookback"]:].values,
                                     self.scfg["day_jump"], self.scfg["zscore"])
        if not trig:
            return
        spy = self.ctx.data.bars("SPY", "1Min", now - timedelta(minutes=self.scfg["spy_low_window_minutes"] + 2))
        if spy.empty:
            return
        window = spy[spy.index >= now - timedelta(minutes=self.scfg["spy_low_window_minutes"])]
        spy_now, spy_low = float(spy["close"].iloc[-1]), float(window["low"].min())
        conf, csig = spike_confirmed(vix_now, vix_high, spy_now, spy_low, self.scfg["retrace_from_high"])
        sig = tsig | csig | {"vix_now": vix_now, "vix_high": vix_high}
        db.journal(self.name, "spike_trigger", signals=sig, note=f"confirmed={conf}")
        if not conf:
            return

        if not news:
            headlines = self.ctx.data.headlines(self.scfg["news_lookback_hours"])
            news = self.ctx.classifier.classify(headlines, sig)
            news["headline_count"] = len(headlines)
            db.set(f"news:VIXB:{today.isoformat()}", news)
            db.journal(self.name, "news_check", signals=sig, news=news,
                       note="proceed" if news["proceed"] else "blocked")
            if news["ongoing"]:
                self.ctx.risk.set_news_block(today, {"answers": news["answers"]})
                self.ctx.notifier.send("VIX spike: Claude classified the shock as ONGOING. "
                                       "No spike fade, and VIX Carry entries are blocked today.")
            if not news["proceed"]:
                return

        chain = self.ctx.data.vix_chain(today, 0, 60)
        curve = self.ctx.data.futures_curve(chain)
        exp = pick_expiry(curve.keys(), today, self.scfg["dte_min"], self.scfg["dte_max"])
        if exp is None:
            db.journal(self.name, "skip", signals=sig, note="no expiry in 14-35 days")
            return
        F, T = curve[exp], max((exp - today).days, 1) / 365
        pick = select_put_debit_spread([q for q in chain if q.expiry == exp], F, T, self.scfg["long_delta"],
                                       self.scfg["width_min"], self.scfg["width_max"])
        if pick is None:
            db.journal(self.name, "skip", signals=sig, note="no strikes matched")
            return
        if self.book.open(pick, self.scfg["risk_per_trade"], sig | {"expiry": exp.isoformat(), "F_expiry": F},
                          news=news):
            db.set(f"entered:VIXB:{today.isoformat()}", True)

    def manage(self, today: date) -> None:
        if not self.ctx.db.open_spreads(self.name):
            return
        chain = self.ctx.data.vix_chain(today, 0, 60)
        ratio = None
        try:
            ratio = self.ctx.data.index_latest("VIX") / self.ctx.data.index_latest("VIX3M")
        except Exception as e:
            log.warning("ratio unavailable: %s", e)
        self.book.manage_exits(chain, today, ratio)
