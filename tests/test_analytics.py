from datetime import date

import numpy as np
import pytest

from bot.analytics import (OptionQuote, black76, black76_delta, front_expiry, implied_forward, implied_vol,
                           net_quote, noise_boundaries, noise_sigma, noise_signal, qqq_shares, reprice_path,
                           select_call_credit_spread, select_put_debit_spread, spread_exit_reason, spread_qty,
                           spike_confirmed, spike_triggered, daily_vol, carry_signals)
from bot.execution import spread_too_wide
from bot.timeutil import last_exit_day

EXP = date(2027, 1, 20)


def q(k, typ, bid, ask, exp=EXP):
    return OptionQuote(f"VIX{exp:%y%m%d}{typ}{int(k * 1000):08d}", exp, k, typ, bid, ask)


def synthetic_chain(F=20.0, T=30 / 365, vol=0.9, strikes=range(12, 41), half_spread=0.05):
    out = []
    for k in strikes:
        for typ in "CP":
            p = black76(F, k, T, vol, typ)
            out.append(q(float(k), typ, max(round(p - half_spread, 2), 0.0), round(p + half_spread, 2)))
    return out


# ------------------------------------------------------------- implied futures
def test_implied_forward_picks_strike_where_call_put_closest():
    quotes = [q(18, "C", 2.9, 3.1), q(18, "P", 0.9, 1.1),     # C-P = 2.0
              q(20, "C", 1.6, 1.8), q(20, "P", 1.5, 1.7),     # C-P = 0.1  <- closest
              q(22, "C", 0.8, 1.0), q(22, "P", 2.6, 2.8)]
    F, K = implied_forward(quotes)
    assert K == 20
    assert F == pytest.approx(20 + 1.7 - 1.6)


def test_implied_forward_recovers_true_forward_from_black76_chain():
    F, K = implied_forward(synthetic_chain(F=21.37))
    assert F == pytest.approx(21.37, abs=0.01)


def test_implied_forward_needs_both_sides():
    assert implied_forward([q(20, "C", 1, 1.2)]) is None


def test_front_expiry_at_least_15_days():
    today = date(2026, 12, 8)
    exps = [date(2026, 12, 16), date(2026, 12, 23), date(2027, 1, 20)]
    assert front_expiry(exps, today, 15) == date(2026, 12, 23)


def test_carry_signals():
    s = carry_signals(f_front=21.0, vix=20.0, vix3m=22.0)
    assert s["basis"] == pytest.approx(0.05)
    assert s["ratio"] == pytest.approx(20 / 22)


# ------------------------------------------------------------- strike selection
def test_black76_delta_and_iv_roundtrip():
    p = black76(20, 24, 0.1, 0.8, "C")
    assert implied_vol(p, 20, 24, 0.1, "C") == pytest.approx(0.8, rel=1e-4)
    assert 0 < black76_delta(20, 24, 0.1, 0.8, "C") < 0.5


def test_call_credit_spread_short_delta_and_width():
    F, T = 20.0, 30 / 365
    pick = select_call_credit_spread(synthetic_chain(F, T), F, T, 0.25, 0.30, 3, 5)
    assert pick is not None
    assert 0.25 <= pick.short_delta <= 0.30
    assert pick.sell.type == pick.buy.type == "C"
    assert 3 <= pick.buy.strike - pick.sell.strike <= 5
    assert pick.sell.strike > F       # OTM call relative to the implied future


def test_strikes_follow_forward_not_spot():
    T = 30 / 365
    lo = select_call_credit_spread(synthetic_chain(18, T), 18, T)
    hi = select_call_credit_spread(synthetic_chain(24, T), 24, T)
    assert hi.sell.strike > lo.sell.strike


def test_put_debit_spread_long_near_forward_short_below():
    F, T = 20.0, 25 / 365
    pick = select_put_debit_spread(synthetic_chain(F, T), F, T, 0.50, 3, 5)
    assert pick.buy.type == "P" and abs(pick.buy.strike - F) <= 1
    assert 3 <= pick.buy.strike - pick.sell.strike <= 5


def test_no_spread_if_width_unavailable():
    F, T = 20.0, 30 / 365
    chain = [x for x in synthetic_chain(F, T) if x.strike <= 24]   # nothing 3+ above the short
    assert select_call_credit_spread(chain, F, T) is None


# ------------------------------------------------------------- spread pricing / execution
def test_net_quote_credit_spread_sign_and_gap():
    short, long = q(24, "C", 1.00, 1.10), q(28, "C", 0.40, 0.50)
    nq = net_quote([(long, "buy"), (short, "sell")])
    assert nq.mid == pytest.approx(0.45 - 1.05)       # negative = credit
    assert nq.natural == pytest.approx(0.50 - 1.00)   # worst: receive less
    assert nq.gap == pytest.approx(0.20)


def test_reprice_moves_toward_worse_side_and_caps_at_natural():
    short, long = q(24, "C", 1.00, 1.20), q(28, "C", 0.40, 0.60)
    nq = net_quote([(long, "buy"), (short, "sell")])
    path = reprice_path(nq, 0.10, 9)
    assert path[0] == pytest.approx(round(nq.mid, 2))
    assert all(b >= a for a, b in zip(path, path[1:]))   # credit shrinks = price rises
    assert path[-1] <= round(nq.natural, 2) + 1e-9


def test_wide_market_skipped():
    a, b = q(20, "P", 1.0, 1.6), q(17, "P", 0.2, 0.5)
    nq = net_quote([(a, "buy"), (b, "sell")])
    assert spread_too_wide(nq, 0.15)
    tight = net_quote([(q(20, "P", 1.50, 1.55), "buy"), (q(17, "P", 0.40, 0.42), "sell")])
    assert not spread_too_wide(tight, 0.15)


# ------------------------------------------------------------- exits
def test_credit_spread_exits():
    assert spread_exit_reason("credit_call", 1.00, 4, 0.50) == "take_profit"
    assert spread_exit_reason("credit_call", 1.00, 4, 2.00) == "stop_loss"    # loss = 1x credit
    assert spread_exit_reason("credit_call", 1.00, 4, 1.40) is None


def test_debit_spread_exits():
    # debit 1.50, width 4 -> max profit 2.50, take profit at +1.25, stop at -0.75
    assert spread_exit_reason("debit_put", 1.50, 4, 2.75) == "take_profit"
    assert spread_exit_reason("debit_put", 1.50, 4, 0.75) == "stop_loss"
    assert spread_exit_reason("debit_put", 1.50, 4, 1.80) is None


def test_monday_before_wednesday_expiry():
    is_td = lambda d: d.weekday() < 5
    assert last_exit_day(date(2027, 1, 20), is_td) == date(2027, 1, 18)
    # Monday holiday (MLK day 2027-01-18) -> previous Friday
    assert last_exit_day(date(2027, 1, 20), lambda d: is_td(d) and d != date(2027, 1, 18)) == date(2027, 1, 15)


# ------------------------------------------------------------- sizing
def test_spread_qty_risk_budget():
    # $100k, 2% = $2,000; max loss 3.2 pts = $320/spread -> 6 spreads
    assert spread_qty(100_000, 0.02, 3.2) == 6
    assert spread_qty(10_000, 0.02, 3.2) == 0


def test_qqq_shares_vol_target():
    # 100k * 2% / (1% * 500) = 400 shares
    assert qqq_shares(100_000, 500, 0.01) == 400


def test_qqq_shares_leverage_cap():
    assert qqq_shares(100_000, 500, 0.002) == 400            # would be 2000; cap 2x = 400
    assert qqq_shares(100_000, 500, 0.001, max_leverage=2) == 400


def test_qqq_shares_halved_and_buying_power():
    assert qqq_shares(100_000, 500, 0.02, halve=True) == 100
    assert qqq_shares(100_000, 500, 0.01, buying_power=50_000) == 98


def test_daily_vol():
    closes = [100 * (1.01 ** i) for i in range(20)]
    assert daily_vol(closes, 14) == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------- noise area
def test_noise_sigma_mean_abs_move_last_n_days():
    opens = [100, 100, 100]
    closes = np.array([[101, 102], [99, 98], [100, 103]], dtype=float)
    sig = noise_sigma(opens, closes, lookback=2)
    assert sig == pytest.approx([0.005, 0.025])   # uses only the last 2 days


def test_noise_sigma_ignores_missing_minutes():
    sig = noise_sigma([100, 100], np.array([[101, np.nan], [103, 102]]), 2)
    assert sig == pytest.approx([0.02, 0.02])


def test_noise_boundaries_use_max_and_min_of_open_and_prev_close():
    up, lo = noise_boundaries(today_open=100, prev_close=102, sigma=[0.01])
    assert up[0] == pytest.approx(102 * 1.01)
    assert lo[0] == pytest.approx(100 * 0.99)


def test_noise_signal_rules():
    U, L = 101.0, 99.0
    assert noise_signal(0, 101.5, U, L, 100) == 1        # break up -> long
    assert noise_signal(0, 98.5, U, L, 100) == -1        # break down -> short
    assert noise_signal(0, 100, U, L, 100) == 0
    assert noise_signal(1, 98.0, U, L, 100) == -1        # long + opposite break -> reverse
    assert noise_signal(1, 100.5, U, L, 100) == 0        # below max(U, VWAP) -> stopped
    assert noise_signal(1, 101.5, U, L, 102) == 0        # VWAP above price -> stopped
    assert noise_signal(1, 102.5, U, L, 102) == 1        # hold
    assert noise_signal(-1, 101.5, U, L, 100) == 1       # short + up break -> reverse
    assert noise_signal(-1, 99.5, U, L, 100) == 0        # above min(L, VWAP) -> stopped
    assert noise_signal(-1, 98.0, U, L, 97) == 0         # VWAP below price -> stopped


# ------------------------------------------------------------- spike
def test_spike_trigger_day_jump_and_zscore():
    base = [15.0 + 0.1 * (i % 3) for i in range(20)]
    ok, s = spike_triggered(18.1, 15.0, base)
    assert ok and s["day_change"] >= 0.20
    ok2, s2 = spike_triggered(16.0, 15.5, base)
    assert ok2 and s2["zscore"] > 2.5
    ok3, _ = spike_triggered(15.1, 15.0, base)
    assert not ok3


def test_spike_confirmation():
    assert spike_confirmed(27.0, 30.0, 500.5, 500.0)[0]
    assert not spike_confirmed(28.0, 30.0, 500.5, 500.0)[0]   # only 6.7% off high
    assert not spike_confirmed(27.0, 30.0, 499.0, 500.0)[0]   # SPY under its 30-min low


def test_credit_spread_falls_back_to_nearest_delta_within_tolerance():
    F, T = 20.0, 30 / 365
    full = synthetic_chain(F, T)
    # remove every strike whose delta is inside 0.25-0.30
    from bot.analytics import quote_delta
    gap = [x for x in full if not (x.type == "C" and 0.25 <= (quote_delta(x, F, T) or 0) <= 0.30)]
    pick = select_call_credit_spread(gap, F, T, 0.25, 0.30, 3, 5, tolerance=0.05)
    assert pick is not None and 0.20 <= pick.short_delta <= 0.35
    assert select_call_credit_spread(gap, F, T, 0.25, 0.30, 3, 5, tolerance=0.0) is None
