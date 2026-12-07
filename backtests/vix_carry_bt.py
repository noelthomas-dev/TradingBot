"""Strategy 1 backtest — VIX carry, with a short VIX futures position standing in for the
bearish options spread (free Cboe futures settlements + VIX/VIX3M history, 2010-present).

Proxy rules (all from the live strategy, translated to futures):
  signal at day t close: basis = (F_front - VIX)/VIX with F_front = first future >= 15 days out,
                         ratio = VIX/VIX3M.  Entry if basis > 5%, ratio < 0.92, VIX < 30.
  entry at day t+1 settle (no look-ahead), short the future expiring 20-45 days out.
  size: a `stop_points` adverse move = 2% of equity (the spread's risk budget).
  exits (checked at each settle): +take_profit_risk_frac x risk (≈50% of max profit),
         -1x risk (loss capped at 2%, mimicking the spread's defined max loss),
         ratio > 1.0, or the Monday before expiry.  Max 3 open, one new entry per day.
Walk-forward: the spec parameters are fixed (nothing fitted). Separately, an expanding-window
walk-forward picks stop_points each year using ONLY prior years, to check robustness."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .common import OUT, md_table, metrics, num, pct, window_stats, yearly_table
from .vix_data import futures_history, index_history


@dataclass
class Params:
    basis_min: float = 0.05
    ratio_max: float = 0.92
    vix_max: float = 30
    front_min_days: int = 15
    dte_min: int = 20
    dte_max: int = 45
    risk: float = 0.02
    max_open: int = 3
    stop_points: float = 3.0
    tp_frac: float = 0.5
    exit_ratio: float = 1.0


def load_inputs(refresh=False, start="2010-01-01"):
    vix = index_history("VIX", refresh)["close"].rename("vix")
    v3 = index_history("VIX3M", refresh)["close"].rename("vix3m")
    fut = futures_history(2010, refresh)
    df = pd.concat([vix, v3], axis=1).dropna()
    df = df[df.index >= start]
    return df, fut


def build_panel(df: pd.DataFrame, fut: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Per day: F_front, the tradeable contract (20-45 DTE) and the settle of every contract."""
    fut = fut.copy()
    fut["dte"] = (pd.to_datetime(fut["expiry"]) - fut["date"]).dt.days
    piv = fut.pivot_table(index="date", columns="expiry", values="settle")
    front, trade_exp = {}, {}
    for d, g in fut.groupby("date"):
        g = g.sort_values("dte")
        f = g[g["dte"] >= p.front_min_days]
        if len(f):
            front[d] = float(f["settle"].iloc[0])
        t = g[(g["dte"] >= p.dte_min) & (g["dte"] <= p.dte_max)]
        if len(t):
            mid = (p.dte_min + p.dte_max) / 2
            trade_exp[d] = t.iloc[(t["dte"] - mid).abs().argmin()]["expiry"]
    out = df.copy()
    out["f_front"] = pd.Series(front)
    out["trade_exp"] = pd.Series(trade_exp)
    out["basis"] = (out["f_front"] - out["vix"]) / out["vix"]
    out["ratio"] = out["vix"] / out["vix3m"]
    return out.dropna(subset=["f_front"]), piv


def monday_before(exp: date) -> date:
    d = exp - timedelta(days=2)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def run(panel: pd.DataFrame, piv: pd.DataFrame, p: Params, equity0: float = 100_000.0):
    eq, cash_pnl = equity0, 0.0
    positions, trades, curve = [], [], {}
    days = list(panel.index)
    pending_entry = False
    for i, d in enumerate(days):
        row = panel.loc[d]
        # 1) execute yesterday's signal at today's settle
        if pending_entry and len(positions) < p.max_open and isinstance(row["trade_exp"], date):
            exp = row["trade_exp"]
            px = piv.at[d, exp] if exp in piv.columns else np.nan
            if px == px and d.date() < monday_before(exp):
                units = eq * p.risk / (p.stop_points * 1000)
                positions.append({"entry_date": d, "exp": exp, "entry": px, "units": units, "last": px,
                                  "risk": eq * p.risk})
        pending_entry = False
        # 2) mark and exits
        day_pnl = 0.0
        still = []
        for pos in positions:
            px = piv.at[d, pos["exp"]] if pos["exp"] in piv.columns else np.nan
            if px != px:                      # no settle today (data gap)
                if d.date() >= monday_before(pos["exp"]):
                    px = pos["last"]                # force the deadline exit at the last mark
                else:
                    still.append(pos)
                    continue
            move = pos["entry"] - px            # short: profit when futures fall
            pnl_total = move * pos["units"] * 1000
            reason = None
            if pnl_total >= p.tp_frac * pos["risk"]:
                reason = "take_profit"
            elif pnl_total <= -pos["risk"]:
                reason, pnl_total = "stop_loss", -pos["risk"]   # defined-risk cap
            elif row["ratio"] > p.exit_ratio:
                reason = "ratio_above_1"
            elif d.date() >= monday_before(pos["exp"]):
                reason = "monday_before_expiry"
            prev_total = (pos["entry"] - pos["last"]) * pos["units"] * 1000
            prev_total = max(prev_total, -pos["risk"])
            day_pnl += pnl_total - prev_total
            pos["last"] = px
            if reason:
                trades.append({"entry_date": pos["entry_date"].date(), "exit_date": d.date(), "exp": pos["exp"],
                               "entry": pos["entry"], "exit": px, "pnl": pnl_total, "pnl_r": pnl_total / pos["risk"],
                               "reason": reason})
            else:
                still.append(pos)
        positions = still
        eq += day_pnl
        curve[d] = eq
        # 3) signal at today's close for tomorrow
        if row["basis"] > p.basis_min and row["ratio"] < p.ratio_max and row["vix"] < p.vix_max:
            pending_entry = True
    return pd.Series(curve), pd.DataFrame(trades)


def walk_forward(panel, piv, grid=(2.0, 3.0, 4.0), first_test_year=2013):
    """Expanding window: for each test year pick stop_points by Sharpe on PRIOR years only."""
    years = sorted(set(panel.index.year))
    segs, choices = [], {}
    eq0 = 100_000.0
    for y in years:
        if y < first_test_year:
            continue
        train = panel[panel.index.year < y]
        best = max(grid, key=lambda s: (metrics(run(train, piv, Params(stop_points=s))[0])["sharpe"] or -9))
        choices[y] = best
        test = panel[panel.index.year == y]
        # warm start: positions do not carry across the yearly boundary (conservative)
        c, _ = run(test, piv, Params(stop_points=best), eq0)
        segs.append(c)
        eq0 = c.iloc[-1]
    return pd.concat(segs), choices


def report(refresh=False) -> tuple[str, pd.Series]:
    df, fut = load_inputs(refresh)
    p = Params()
    panel, piv = build_panel(df, fut, p)
    curve, trades = run(panel, piv, p)
    m = metrics(curve)
    lines = ["# Strategy 1 — VIX carry (futures proxy)", "",
             f"Data: {panel.index[0].date()} → {panel.index[-1].date()}, {len(trades)} trades. "
             "Spec parameters, nothing fitted.", "",
             f"- CAGR {pct(m['cagr'])} | Sharpe {num(m['sharpe'])} | Max drawdown {pct(m['max_dd'])} | "
             f"Worst month {pct(m['worst_month'])} ({m['worst_month_date']})",
             f"- Win rate {pct((trades['pnl'] > 0).mean()) if len(trades) else 'n/a'} | "
             f"Avg trade {num(trades['pnl_r'].mean()) if len(trades) else 'n/a'} R (R = 2% risk budget)", ""]
    if len(trades):
        lines += ["Exit reasons: " + ", ".join(f"{k} {v}" for k, v in trades["reason"].value_counts().items()), ""]
    lines += ["## Stress windows", "", "| window | return | max DD | trades open/entered |", "|---|---|---|---|"]
    for name, a, b in [("Feb 2018 (Volmageddon)", "2018-02-01", "2018-02-28"),
                       ("Mar 2020 (COVID)", "2020-03-01", "2020-03-31"),
                       ("Aug 2024 (yen carry unwind)", "2024-08-01", "2024-08-31")]:
        w = window_stats(curve, a, b)
        n = 0 if trades.empty else int(((pd.to_datetime(trades["entry_date"]) <= b) &
                                        (pd.to_datetime(trades["exit_date"]) >= a)).sum())
        lines.append(f"| {name} | {pct(w['return'])} | {pct(w['max_dd'])} | {n} |")
    lines += ["", "## By year", "", md_table(yearly_table(curve), {"return": pct, "max_dd": pct}), ""]
    wf, choices = walk_forward(panel, piv)
    wm = metrics(wf)
    lines += ["## Walk-forward robustness (stop_points chosen on prior years only)", "",
              f"- Choices by year: {choices}",
              f"- Out-of-sample: CAGR {pct(wm['cagr'])} | Sharpe {num(wm['sharpe'])} | Max DD {pct(wm['max_dd'])}", "",
              "Caveat: a short future is NOT a spread. The real trade has capped loss but also a capped gain "
              "(credit), pays bid-ask on two legs, and gap risk is bounded by the long strike. The proxy caps the "
              "loss at the 2% budget to mimic that; it does not model option premium decay."]
    text = "\n".join(lines)
    (OUT / "vix_carry.md").write_text(text)
    curve.to_csv(OUT / "vix_carry_equity.csv")
    trades.to_csv(OUT / "vix_carry_trades.csv", index=False)
    return text, curve
