"""Command line: python -m bot <command>"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback

from .config import ConfigError, load_config, setup_logging

log = logging.getLogger("cli")


def cmd_run(cfg, args):
    from .app import App
    from .notifier import Notifier
    try:
        App(cfg).run()
    except Exception as e:
        log.critical("bot crashed: %s", e, exc_info=True)
        Notifier(cfg.secrets).alert(f"Bot CRASHED: {type(e).__name__}: {str(e)[:300]}\n"
                                    f"Docker will restart it. Check logs/bot.log.")
        raise


def cmd_watchdog(cfg, args):
    """Separate process: alert if no heartbeat for N minutes during market hours."""
    from datetime import timedelta
    from .db import DB
    from .health import heartbeat_age_minutes
    from .notifier import Notifier
    from .timeutil import now_ct, CT
    db = DB(cfg.path("db_path"))
    n = Notifier(cfg.secrets)
    limit = cfg["data"]["heartbeat_alert_minutes"]
    alerted = False
    log.info("watchdog started (limit %s min)", limit)
    while True:
        now = now_ct()
        market = now.weekday() < 5 and (8 * 60 + 30) <= now.hour * 60 + now.minute <= 15 * 60 + 15
        age = heartbeat_age_minutes(db)
        if market and (age is None or age > limit):
            if not alerted:
                n.alert(f"No heartbeat from the bot for {age if age is not None else '∞'} minutes during market hours.")
                alerted = True
        elif age is not None and age <= limit:
            if alerted:
                n.send("✅ Bot heartbeat is back.")
            alerted = False
        time.sleep(60)


def _ctx(cfg):
    from .app import build_context
    return build_context(cfg)


def cmd_status(cfg, args):
    from .app import App
    print(App(cfg).status_text())


def cmd_reset_kill(cfg, args):
    if not args.confirm:
        print("Refusing: re-run with --confirm to reset the kill switch and resume trading.")
        return 2
    ctx = _ctx(cfg)
    eq = ctx.broker.equity()
    if ctx.broker.positions():
        print("Warning: positions are still open at the broker. Review them before restarting.")
    ctx.risk.reset_kill_switch(eq)
    ctx.notifier.alert(f"Kill switch reset by hand. New peak = ${eq:,.0f}. Restart the bot container to resume.")
    print(f"Kill switch reset. Peak equity set to {eq:,.2f}.")


def cmd_pause(cfg, args, value: bool):
    ctx = _ctx(cfg)
    ctx.risk.set_paused(value)
    print("paused" if value else "resumed")


def cmd_check_vix(cfg, args):
    """Check that Alpaca serves the VIX options chain and print the implied futures curve."""
    from .timeutil import now_ct
    from .analytics import front_expiry
    ctx = _ctx(cfg)
    today = now_ct().date()
    chain = ctx.data.vix_chain(today, 0, 70)
    print(f"{len(chain)} VIX option quotes; roots: {sorted({q.symbol[:4].rstrip('0123456789') for q in chain})}")
    curve = ctx.data.futures_curve(chain)
    for e, f in curve.items():
        print(f"  {e}  ({(e - today).days:>2}d)  implied future = {f:.2f}")
    fe = front_expiry(curve, today, cfg.strat("vix_carry")["front_min_days"])
    try:
        vix, v3 = ctx.data.index_latest("VIX"), ctx.data.index_latest("VIX3M")
        print(f"VIX {vix:.2f}  VIX3M {v3:.2f}  ratio {vix / v3:.3f}")
        if fe:
            print(f"F_front ({fe}) = {curve[fe]:.2f}  basis = {(curve[fe] - vix) / vix:+.2%}")
    except Exception as e:
        print("index data failed:", e)


def cmd_report(cfg, args):
    from .app import App
    text = App(cfg).daily_report()
    print(text or "not a trading day")


def cmd_test_notify(cfg, args):
    from .notifier import Notifier
    ok = Notifier(cfg.secrets).send("✅ tradingbot test message")
    print("sent" if ok else "FAILED (check logs)")


def cmd_backtest(cfg, args):
    from backtests import run_all
    run_all.main(args.which, refresh=args.refresh)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bot", description="Autonomous VIX/QQQ paper-trading bot")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="run the scheduler (all strategies)")
    sub.add_parser("watchdog", help="heartbeat watchdog (separate process)")
    sub.add_parser("status", help="print positions, P&L, flags")
    r = sub.add_parser("reset-kill-switch", help="manual restart after the kill switch")
    r.add_argument("--confirm", action="store_true")
    sub.add_parser("pause")
    sub.add_parser("resume")
    sub.add_parser("check-vix", help="verify VIX options access + implied futures curve")
    sub.add_parser("report", help="build and send today's report now")
    sub.add_parser("test-notify", help="send a Telegram test message")
    b = sub.add_parser("backtest")
    b.add_argument("which", nargs="?", default="all", choices=["all", "vix-carry", "qqq", "spike-events", "combined"])
    b.add_argument("--refresh", action="store_true", help="re-download cached data")
    args = p.parse_args(argv)

    try:
        cfg = load_config(require_secrets=args.cmd != "backtest")
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}", file=sys.stderr)
        return 1
    setup_logging(cfg)
    handlers = {
        "run": cmd_run, "watchdog": cmd_watchdog, "status": cmd_status, "reset-kill-switch": cmd_reset_kill,
        "pause": lambda c, a: cmd_pause(c, a, True), "resume": lambda c, a: cmd_pause(c, a, False),
        "check-vix": cmd_check_vix, "report": cmd_report, "test-notify": cmd_test_notify, "backtest": cmd_backtest,
    }
    return handlers[args.cmd](cfg, args) or 0


if __name__ == "__main__":
    sys.exit(main())
