from datetime import date, datetime

import pytest

from bot.config import ConfigError, assert_paper
from bot.risk import AccountState, Leg, OrderIntent, RiskManager, parse_occ
from bot.timeutil import CT, flatten_time
from tests.conftest import make_session

DAY = date(2026, 12, 8)
EXP = "270113"  # 36 DTE from DAY (within 20-45)
SHORT, LONG = f"VIX{EXP}C00024000", f"VIX{EXP}C00028000"


def at(h, m, session=None):
    return datetime(DAY.year, DAY.month, DAY.day, h, m, tzinfo=CT)


def acct(now=None, equity=100_000, bp=200_000, spreads=None, qqq=0.0, session=None):
    return AccountState(equity, bp, now or at(10, 0), session or make_session(DAY), spreads or {}, qqq)


def spread_intent(strategy="VIXA", max_loss=1_500, legs=None, qty=5, action="entry"):
    legs = legs or [Leg(LONG, "buy"), Leg(SHORT, "sell")]
    return OrderIntent(strategy, action, legs, qty=qty, price=1.0, max_loss=max_loss)


def qqq_intent(qty=100, price=500, action="entry", side="buy"):
    return OrderIntent("QQQ", action, symbol="QQQ", side=side, qty=qty, price=price)


@pytest.fixture
def rm(cfg, db):
    return RiskManager(cfg, db)


# ------------------------------------------------------------- paper only
def test_paper_only():
    assert_paper("https://paper-api.alpaca.markets")
    assert_paper("https://paper-api.alpaca.markets/v2/")
    with pytest.raises(ConfigError):
        assert_paper("https://api.alpaca.markets")
    with pytest.raises(ConfigError):
        assert_paper("")


# ------------------------------------------------------------- structure
def test_occ_parse():
    assert parse_occ("VIXW261216C00020500") == ("VIXW", date(2026, 12, 16), "C", 20.5)


def test_approves_valid_spread(rm):
    assert rm.approve(spread_intent(), acct())


@pytest.mark.parametrize("legs,why", [
    ([Leg(SHORT, "sell")], "naked"),
    ([Leg(SHORT, "sell"), Leg(LONG, "sell")], "two shorts"),
    ([Leg(SHORT, "sell"), Leg(f"VIX{EXP}P00028000", "buy")], "mixed types"),
    ([Leg(SHORT, "sell"), Leg("VIX270217C00028000", "buy")], "different expiry"),
    ([Leg(SHORT, "sell", 2), Leg(LONG, "buy", 1)], "ratio"),
    ([Leg("SPY270113C00600000", "sell"), Leg("SPY270113C00605000", "buy")], "not VIX"),
])
def test_rejects_non_vertical_or_naked(rm, legs, why):
    assert not rm.approve(spread_intent(legs=legs), acct()), why


def test_naked_rejected_even_for_exit(rm):
    assert not rm.approve(spread_intent(legs=[Leg(SHORT, "buy")], action="exit"), acct())


def test_vix_strategy_cannot_trade_shares(rm):
    it = OrderIntent("VIXA", "entry", symbol="QQQ", side="buy", qty=1, price=1, max_loss=1)
    assert not rm.approve(it, acct())


def test_qqq_strategy_shares_only(rm):
    assert not rm.approve(OrderIntent("QQQ", "entry", symbol="SPY", side="buy", qty=1, price=500), acct())
    assert not rm.approve(OrderIntent("QQQ", "entry", [Leg(LONG, "buy"), Leg(SHORT, "sell")], qty=1), acct())


# ------------------------------------------------------------- kill switch
def test_kill_switch_fires_at_15pct_and_blocks_entries(rm):
    assert not rm.update_equity(100_000)
    assert not rm.update_equity(90_000)
    assert rm.update_equity(85_000)          # 15% drawdown -> fires once
    assert not rm.update_equity(80_000)      # already active
    assert rm.kill_active
    assert not rm.approve(spread_intent(), acct())
    assert not rm.approve(qqq_intent(), acct())
    assert rm.approve(qqq_intent(action="exit", side="sell"), acct())   # exits still allowed


def test_kill_switch_peak_tracks_new_highs(rm):
    rm.update_equity(100_000)
    rm.update_equity(120_000)
    assert not rm.update_equity(103_000)     # 14.2% below 120k
    assert rm.update_equity(101_000)         # 15.8% below


def test_kill_switch_reset_only_by_hand(rm):
    rm.update_equity(100_000)
    rm.update_equity(80_000)
    assert rm.kill_active
    rm.set_paused(False)
    assert rm.kill_active                    # /resume does not clear it
    rm.reset_kill_switch(80_000)
    assert not rm.kill_active
    assert rm.peak_equity() == 80_000


# ------------------------------------------------------------- daily loss limits
def test_daily_limit_blocks_only_that_strategy(rm):
    newly = rm.check_daily_limits({"VIXA": -3_100, "QQQ": -500, "VIXB": 0}, 100_000, DAY)
    assert newly == ["VIXA"]
    assert not rm.approve(spread_intent(), acct())
    assert rm.approve(qqq_intent(), acct())
    assert rm.check_daily_limits({"VIXA": -4_000}, 100_000, DAY) == []   # alert once
    assert not rm.daily_blocked("VIXA", date(2026, 12, 9))              # resets next day


def test_qqq_daily_limit_2pct(rm):
    assert rm.check_daily_limits({"QQQ": -1_999}, 100_000, DAY) == []
    assert rm.check_daily_limits({"QQQ": -2_000}, 100_000, DAY) == ["QQQ"]
    assert not rm.approve(qqq_intent(), acct())
    assert rm.approve(qqq_intent(action="exit", side="sell"), acct())


# ------------------------------------------------------------- per-trade risk, caps, windows
def test_vixa_risk_per_trade_2pct(rm):
    assert rm.approve(spread_intent(max_loss=2_000), acct())
    assert not rm.approve(spread_intent(max_loss=2_100), acct())


def test_vixb_risk_per_trade_1_5pct(rm):
    legs = [Leg(f"VIX{EXP}P00020000", "buy"), Leg(f"VIX{EXP}P00016000", "sell")]
    exp_ok = "261230"   # 22 DTE (14-35)
    legs = [Leg(f"VIX{exp_ok}P00020000", "buy"), Leg(f"VIX{exp_ok}P00016000", "sell")]
    assert rm.approve(spread_intent("VIXB", 1_500, legs), acct())
    assert not rm.approve(spread_intent("VIXB", 1_600, legs), acct())


def test_max_three_open_spreads(rm):
    assert not rm.approve(spread_intent(), acct(spreads={"VIXA": 3}))
    assert rm.approve(spread_intent(), acct(spreads={"VIXA": 2}))


def test_no_vix_entries_first_or_last_15_minutes(rm):
    assert not rm.approve(spread_intent(), acct(now=at(8, 40)))
    assert rm.approve(spread_intent(), acct(now=at(8, 46)))
    assert not rm.approve(spread_intent(), acct(now=at(14, 50)))


def test_dte_window_enforced(rm):
    legs = [Leg("VIX261216C00028000", "buy"), Leg("VIX261216C00024000", "sell")]  # 8 DTE
    assert not rm.approve(spread_intent(legs=legs), acct())


def test_news_block_stops_vixa_only(rm):
    rm.set_news_block(DAY, {"label": "ONGOING"})
    assert not rm.approve(spread_intent(), acct())
    assert rm.approve(qqq_intent(), acct())


def test_pause_blocks_entries_not_exits(rm):
    rm.set_paused(True)
    assert not rm.approve(spread_intent(), acct())
    assert rm.approve(spread_intent(action="exit", legs=[Leg(LONG, "sell"), Leg(SHORT, "buy")]), acct())
    rm.set_paused(False)
    assert rm.approve(spread_intent(), acct())


def test_disabled_strategy_blocked(rm, cfg):
    cfg.raw["strategies"]["qqq_momentum"]["enabled"] = False
    assert not rm.approve(qqq_intent(), acct())


def test_market_closed_blocks_entries(rm):
    a = acct()
    a.session = None
    assert not rm.approve(qqq_intent(), a)


# ------------------------------------------------------------- QQQ
def test_qqq_leverage_cap_2x(rm):
    assert rm.approve(qqq_intent(qty=400, price=500), acct())
    assert not rm.approve(qqq_intent(qty=401, price=500), acct())


def test_qqq_buying_power(rm):
    assert not rm.approve(qqq_intent(qty=300, price=500), acct(bp=100_000))


def test_qqq_no_entries_after_flatten_time(rm):
    assert rm.approve(qqq_intent(), acct(now=at(14, 30)))
    assert not rm.approve(qqq_intent(), acct(now=at(14, 58)))


def test_flatten_time_early_close():
    s = make_session(DAY, close_hour=12)
    assert flatten_time(s, "14:58").strftime("%H:%M") == "11:58"
    assert flatten_time(make_session(DAY), "14:58").strftime("%H:%M") == "14:58"


def test_every_decision_is_journaled(rm, db):
    rm.approve(qqq_intent(), acct())
    rows = db.query("SELECT action FROM journal")
    assert rows and rows[-1]["action"].startswith("risk_")
