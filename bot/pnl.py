"""Per-strategy P&L attribution by client_order_id prefix.

Daily P&L of a strategy = cash flow of its fills today + (mark value of its holdings now
- mark value of its holdings at the start of the day). That identity equals realized
profit from today's fills plus the change in unrealized profit on open positions."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

from .config import STRATEGY_PREFIX

STRATEGIES = tuple(STRATEGY_PREFIX)


@dataclass(frozen=True)
class Fill:
    client_order_id: str
    symbol: str
    side: str          # "buy" | "sell"
    qty: float
    price: float
    multiplier: float = 1.0


def strategy_of(client_order_id: str | None) -> str | None:
    if not client_order_id:
        return None
    for name, prefix in STRATEGY_PREFIX.items():
        if client_order_id.startswith(prefix):
            return name
    return None


def cash_flows(fills: Iterable[Fill]) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for f in fills:
        s = strategy_of(f.client_order_id)
        if s is None:
            continue
        sign = 1 if f.side == "sell" else -1
        out[s] += sign * f.qty * f.price * f.multiplier
    return dict(out)


def holdings(fills: Iterable[Fill]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for f in fills:
        s = strategy_of(f.client_order_id)
        if s is None:
            continue
        out[s][f.symbol] += f.qty if f.side == "buy" else -f.qty
    return {s: {k: v for k, v in h.items() if abs(v) > 1e-9} for s, h in out.items()}


def mark_value(hold: Mapping[str, Mapping[str, float]], prices: Mapping[str, float],
               multipliers: Mapping[str, float] | None = None) -> dict[str, float]:
    multipliers = multipliers or {}
    out = {}
    for s, h in hold.items():
        out[s] = sum(q * prices[sym] * multipliers.get(sym, 1.0) for sym, q in h.items() if sym in prices)
    return out


def attribute(fills_today: Iterable[Fill], marks_now: Mapping[str, float],
              marks_start: Mapping[str, float]) -> dict[str, float]:
    fills_today = list(fills_today)
    cf = cash_flows(fills_today)
    return {s: round(cf.get(s, 0.0) + marks_now.get(s, 0.0) - marks_start.get(s, 0.0), 2)
            for s in STRATEGIES}


def trade_counts(fills_today: Iterable[Fill]) -> dict[str, int]:
    seen: dict[str, set] = defaultdict(set)
    for f in fills_today:
        s = strategy_of(f.client_order_id)
        if s:
            seen[s].add(f.client_order_id)
    return {s: len(seen.get(s, ())) for s in STRATEGIES}


def fmt_money(x: float, signed: bool = True) -> str:
    if abs(x) < 0.005:
        return "$0.00"
    sign = "+" if x > 0 else "-"
    return f"{sign if signed else ('-' if x < 0 else '')}${abs(x):,.2f}"
