import pytest

from bot.pnl import Fill, attribute, cash_flows, fmt_money, holdings, mark_value, strategy_of, trade_counts


def test_strategy_of_prefix():
    assert strategy_of("VIXA-20261208-entry-1") == "VIXA"
    assert strategy_of("VIXB-20261208-entry-1-r3") == "VIXB"
    assert strategy_of("QQQ-20261208-exit-2") == "QQQ"
    assert strategy_of("manual-123") is None
    assert strategy_of(None) is None


def test_attribution_separates_strategies():
    fills = [
        # QQQ round trip today: buy 100 @ 500, sell 100 @ 502 -> +200 realized
        Fill("QQQ-1-entry-1", "QQQ", "buy", 100, 500.0),
        Fill("QQQ-1-exit-2", "QQQ", "sell", 100, 502.0),
        # VIXA opens a call credit spread today: sell 24C @ 1.10, buy 28C @ 0.40 (x2, mult 100)
        Fill("VIXA-1-entry-1", "VIX270120C00024000", "sell", 2, 1.10, 100),
        Fill("VIXA-1-entry-1", "VIX270120C00028000", "buy", 2, 0.40, 100),
        # manual trade -> ignored
        Fill("manual", "SPY", "buy", 10, 600.0),
    ]
    marks_start = {"VIXA": 0.0, "QQQ": 0.0, "VIXB": 0.0}
    # now: spread costs 0.50 to close -> mark = 2*100*(0.30 - 0.80) = -100
    hold = holdings(fills)
    assert hold["QQQ"] == {}
    assert hold["VIXA"] == {"VIX270120C00024000": -2, "VIX270120C00028000": 2}
    marks_now = mark_value(hold, {"VIX270120C00024000": 0.80, "VIX270120C00028000": 0.30},
                           {"VIX270120C00024000": 100, "VIX270120C00028000": 100})
    assert marks_now["VIXA"] == pytest.approx(-100)
    pnl = attribute(fills, marks_now, marks_start)
    assert pnl["QQQ"] == pytest.approx(200)
    assert pnl["VIXA"] == pytest.approx(140 - 100)     # credit 140 received, now worth -100 -> +40
    assert pnl["VIXB"] == 0
    assert trade_counts(fills) == {"VIXA": 1, "VIXB": 0, "QQQ": 2}


def test_attribution_unrealized_change_on_held_position():
    # spread held from yesterday: start mark -150, now -90, no fills today -> +60
    pnl = attribute([], {"VIXA": -90.0}, {"VIXA": -150.0})
    assert pnl["VIXA"] == pytest.approx(60)


def test_attribution_close_of_held_position():
    # yesterday mark -150; today buy back for 0.60 net (x2) -> cash -120; now flat
    fills = [Fill("VIXA-x", "S", "buy", 2, 0.80, 100), Fill("VIXA-x", "L", "sell", 2, 0.20, 100)]
    assert cash_flows(fills)["VIXA"] == pytest.approx(-120)
    pnl = attribute(fills, {"VIXA": 0.0}, {"VIXA": -150.0})
    assert pnl["VIXA"] == pytest.approx(30)


def test_fmt_money():
    assert fmt_money(42.1) == "+$42.10"
    assert fmt_money(-31.2) == "-$31.20"
    assert fmt_money(0) == "$0.00"
