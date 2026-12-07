"""Pure math, no I/O. Implied futures, Black-76, strike selection, spread quotes,
noise-area boundaries, and position sizing. Everything here is unit-tested."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Sequence

import numpy as np


# --------------------------------------------------------------------------- options
@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    expiry: date
    strike: float
    type: str          # "C" or "P"
    bid: float
    ask: float
    iv: float | None = None

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def valid(self) -> bool:
        return self.bid is not None and self.ask is not None and self.ask > 0 and self.bid >= 0 and self.ask >= self.bid


def implied_forward(quotes: Iterable[OptionQuote]) -> tuple[float, float] | None:
    """F = K + C - P at the strike where call and put mid prices are closest.
    Returns (F, K) or None if no strike has both a valid call and put."""
    calls, puts = {}, {}
    for q in quotes:
        if not q.valid or q.ask <= 0:
            continue
        (calls if q.type == "C" else puts)[q.strike] = q.mid
    common = sorted(set(calls) & set(puts))
    if not common:
        return None
    k = min(common, key=lambda s: (abs(calls[s] - puts[s]), s))
    return k + calls[k] - puts[k], k


def front_expiry(expiries: Iterable[date], today: date, min_days: int) -> date | None:
    cands = sorted(e for e in set(expiries) if (e - today).days >= min_days)
    return cands[0] if cands else None


def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black76(F: float, K: float, T: float, sigma: float, typ: str) -> float:
    if T <= 0 or sigma <= 0:
        return max(F - K, 0.0) if typ == "C" else max(K - F, 0.0)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    if typ == "C":
        return F * _ncdf(d1) - K * _ncdf(d2)
    return K * _ncdf(-d2) - F * _ncdf(-d1)


def black76_delta(F: float, K: float, T: float, sigma: float, typ: str) -> float:
    """Delta with respect to the futures price (undiscounted)."""
    if T <= 0 or sigma <= 0:
        itm = F > K if typ == "C" else F < K
        return (1.0 if typ == "C" else -1.0) if itm else 0.0
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    return _ncdf(d1) if typ == "C" else _ncdf(d1) - 1


def implied_vol(price: float, F: float, K: float, T: float, typ: str) -> float | None:
    intrinsic = max(F - K, 0.0) if typ == "C" else max(K - F, 0.0)
    if T <= 0 or price <= intrinsic + 1e-6:
        return None
    lo, hi = 1e-3, 8.0
    if black76(F, K, T, hi, typ) < price:
        return None
    for _ in range(100):
        m = (lo + hi) / 2
        if black76(F, K, T, m, typ) > price:
            hi = m
        else:
            lo = m
    return (lo + hi) / 2


def quote_delta(q: OptionQuote, F: float, T: float) -> float | None:
    """Delta relative to the implied future F (not spot VIX). Vol is backed out of the
    mid with Black-76 against F; falls back to the feed's IV."""
    sigma = implied_vol(q.mid, F, q.strike, T, q.type) or q.iv
    if not sigma:
        return None
    return black76_delta(F, q.strike, T, sigma, q.type)


@dataclass(frozen=True)
class SpreadPick:
    kind: str                 # credit_call | debit_put | debit_call
    buy: OptionQuote          # long leg
    sell: OptionQuote         # short leg
    width: float
    short_delta: float | None = None
    long_delta: float | None = None

    @property
    def legs(self) -> list[tuple[OptionQuote, str]]:
        return [(self.buy, "buy"), (self.sell, "sell")]


def _by_strike(quotes: Iterable[OptionQuote], typ: str) -> dict[float, OptionQuote]:
    return {q.strike: q for q in quotes if q.type == typ and q.valid and q.ask > 0}


def _pick_width(strikes: dict[float, OptionQuote], base: float, direction: int,
                wmin: float, wmax: float) -> OptionQuote | None:
    """Narrowest available strike between wmin and wmax points away from base."""
    cands = sorted((abs(k - base), k) for k in strikes
                   if direction * (k - base) >= wmin - 1e-9 and direction * (k - base) <= wmax + 1e-9)
    return strikes[cands[0][1]] if cands else None


def select_call_credit_spread(quotes: Sequence[OptionQuote], F: float, T: float,
                              dmin: float = 0.25, dmax: float = 0.30,
                              wmin: float = 3, wmax: float = 5, tolerance: float = 0.05) -> SpreadPick | None:
    """Short call at ~0.25-0.30 delta (vs F), long call 3-5 points above. VIX strikes are 1
    point apart, so delta can jump ~0.09 between strikes; if no strike lands inside the
    window, take the nearest one within `tolerance` of it ("about 0.25-0.30")."""
    calls = _by_strike(quotes, "C")
    target = (dmin + dmax) / 2
    inside, near = None, None
    for k, q in calls.items():
        d = quote_delta(q, F, T)
        if d is None:
            continue
        if dmin - 1e-9 <= d <= dmax + 1e-9:
            if inside is None or abs(d - target) < abs(inside[0] - target):
                inside = (d, q)
        elif dmin - tolerance <= d <= dmax + tolerance:
            if near is None or abs(d - target) < abs(near[0] - target):
                near = (d, q)
    best = inside or near
    if not best:
        return None
    short = best[1]
    long = _pick_width(calls, short.strike, +1, wmin, wmax)
    if not long:
        return None
    return SpreadPick("credit_call", buy=long, sell=short, width=long.strike - short.strike,
                      short_delta=best[0], long_delta=quote_delta(long, F, T))


def _select_debit(quotes, F, T, typ, long_delta, wmin, wmax, kind) -> SpreadPick | None:
    legs = _by_strike(quotes, typ)
    best = None
    for k, q in legs.items():
        d = quote_delta(q, F, T)
        if d is None:
            continue
        err = abs(abs(d) - long_delta)
        if best is None or err < best[0]:
            best = (err, d, q)
    if not best:
        return None
    long = best[2]
    direction = -1 if typ == "P" else +1  # put spread: short lower; call spread: short higher
    short = _pick_width(legs, long.strike, direction, wmin, wmax)
    if not short:
        return None
    return SpreadPick(kind, buy=long, sell=short, width=abs(long.strike - short.strike),
                      long_delta=best[1], short_delta=quote_delta(short, F, T))


def select_put_debit_spread(quotes, F, T, long_delta=0.50, wmin=3, wmax=5):
    """Long put near |delta| target (≈ at F), short put 3-5 points lower."""
    return _select_debit(quotes, F, T, "P", long_delta, wmin, wmax, "debit_put")


def select_call_debit_spread(quotes, F, T, long_delta=0.50, wmin=3, wmax=5):
    return _select_debit(quotes, F, T, "C", long_delta, wmin, wmax, "debit_call")


@dataclass(frozen=True)
class NetQuote:
    """Net price of a multi-leg order, Alpaca convention: positive = debit, negative = credit."""
    mid: float
    natural: float   # worst price for us (pay the ask, receive the bid)
    best: float      # best price (pay the bid, receive the ask)

    @property
    def gap(self) -> float:
        return self.natural - self.best

    @property
    def gap_pct_of_mid(self) -> float:
        return float("inf") if abs(self.mid) < 1e-9 else self.gap / abs(self.mid)


def net_quote(legs: Sequence[tuple[OptionQuote, str]]) -> NetQuote:
    mid = nat = best = 0.0
    for q, side in legs:
        s = 1 if side == "buy" else -1
        mid += s * q.mid
        nat += q.ask if s > 0 else -q.bid
        best += q.bid if s > 0 else -q.ask
    return NetQuote(mid, nat, best)


def reprice_path(nq: NetQuote, step_frac: float, steps: int, tick: float = 0.01) -> list[float]:
    """Limit prices to try: start at mid, then move step_frac of the mid->natural distance
    toward the worse side each step; never beyond natural."""
    out = []
    for i in range(steps + 1):
        p = nq.mid + min(i * step_frac, 1.0) * (nq.natural - nq.mid)
        p = round(round(p / tick) * tick, 2)
        if nq.natural >= nq.mid:
            p = min(p, round(nq.natural, 2))
        else:
            p = max(p, round(nq.natural, 2))
        if not out or p != out[-1]:
            out.append(p)
    return out


def spread_max_loss(kind: str, entry_price: float, width: float) -> float:
    """Per spread, in option points (× 100 for dollars). entry_price = |net price|."""
    return (width - entry_price) if kind.startswith("credit") else entry_price


def spread_max_profit(kind: str, entry_price: float, width: float) -> float:
    return entry_price if kind.startswith("credit") else (width - entry_price)


def spread_qty(equity: float, risk_frac: float, max_loss_points: float, multiplier: int = 100) -> int:
    if max_loss_points <= 0:
        return 0
    return int(math.floor(equity * risk_frac / (max_loss_points * multiplier)))


def spread_exit_reason(kind: str, entry_price: float, width: float, value_now: float,
                       take_profit_frac: float = 0.5, credit_stop_mult: float = 1.0,
                       debit_stop_frac: float = 0.5) -> str | None:
    """value_now = current cost to close a credit spread / current value of a debit spread
    (both positive, in points). Returns a reason string or None."""
    if kind.startswith("credit"):
        pnl = entry_price - value_now
        if pnl >= take_profit_frac * entry_price - 1e-9:
            return "take_profit"
        if -pnl >= credit_stop_mult * entry_price - 1e-9:
            return "stop_loss"
    else:
        pnl = value_now - entry_price
        if pnl >= take_profit_frac * (width - entry_price) - 1e-9:
            return "take_profit"
        if -pnl >= debit_stop_frac * entry_price - 1e-9:
            return "stop_loss"
    return None


# --------------------------------------------------------------------------- VIX signals
def carry_signals(f_front: float, vix: float, vix3m: float) -> dict:
    return {"basis": (f_front - vix) / vix, "ratio": vix / vix3m, "vix": vix, "vix3m": vix3m,
            "f_front": f_front}


def spike_triggered(vix_now: float, vix_prev_close: float, closes_20: Sequence[float],
                    day_jump: float = 0.20, z: float = 2.5) -> tuple[bool, dict]:
    arr = np.asarray(closes_20, dtype=float)
    mu, sd = float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    chg = vix_now / vix_prev_close - 1
    zscore = (vix_now - mu) / sd if sd > 0 else 0.0
    return (chg >= day_jump or zscore > z), {"day_change": chg, "zscore": zscore, "mean20": mu, "sd20": sd}


def spike_confirmed(vix_now: float, vix_intraday_high: float, spy_now: float, spy_low_30m: float,
                    retrace: float = 0.10) -> tuple[bool, dict]:
    fall = 1 - vix_now / vix_intraday_high
    ok = fall >= retrace - 1e-9 and spy_now > spy_low_30m
    return ok, {"fall_from_high": fall, "spy_now": spy_now, "spy_low_30m": spy_low_30m}


# --------------------------------------------------------------------------- noise area
def noise_sigma(day_opens: Sequence[float], day_closes: np.ndarray, lookback: int) -> np.ndarray:
    """day_closes: (n_days, n_minutes) closes by minute index (NaN where missing), oldest
    first; day_opens: matching session opens. Returns sigma per minute index using the
    LAST `lookback` days: mean |close_t / open - 1|."""
    opens = np.asarray(day_opens, dtype=float)[-lookback:, None]
    closes = np.asarray(day_closes, dtype=float)[-lookback:]
    moves = np.abs(closes / opens - 1)
    with np.errstate(invalid="ignore"):
        return np.nanmean(moves, axis=0)


def noise_boundaries(today_open: float, prev_close: float, sigma) -> tuple[np.ndarray, np.ndarray]:
    sigma = np.asarray(sigma, dtype=float)
    upper = max(today_open, prev_close) * (1 + sigma)
    lower = min(today_open, prev_close) * (1 - sigma)
    return upper, lower


def vwap(prices: Sequence[float], volumes: Sequence[float]) -> float:
    p, v = np.asarray(prices, float), np.asarray(volumes, float)
    return float((p * v).sum() / v.sum()) if v.sum() > 0 else float(p[-1])


def noise_signal(pos: int, price: float, upper: float, lower: float, vw: float) -> int:
    """Target position sign at a check time (+1 long, -1 short, 0 flat)."""
    if pos > 0:
        if price < lower:
            return -1                      # reverse
        return 0 if price < max(upper, vw) else 1
    if pos < 0:
        if price > upper:
            return 1                       # reverse
        return 0 if price > min(lower, vw) else -1
    if price > upper:
        return 1
    if price < lower:
        return -1
    return 0


def daily_vol(closes: Sequence[float], lookback: int = 14) -> float:
    c = np.asarray(closes, float)[-(lookback + 1):]
    r = np.diff(c) / c[:-1]
    return float(np.std(r, ddof=1)) if len(r) > 1 else float("nan")


def qqq_shares(equity: float, price: float, vol: float, target: float = 0.02,
               max_leverage: float = 2.0, halve: bool = False,
               buying_power: float | None = None) -> int:
    """shares = (equity × target) / (vol × price), capped at max_leverage × equity,
    halved if VIX/VIX3M > 1, and limited by buying power."""
    if price <= 0 or not vol or vol != vol or vol <= 0:
        return 0
    shares = equity * target / (vol * price)
    shares = min(shares, max_leverage * equity / price)
    if halve:
        shares /= 2
    if buying_power is not None:
        shares = min(shares, max(buying_power, 0) * 0.98 / price)
    return max(int(math.floor(shares)), 0)
