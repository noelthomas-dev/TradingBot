"""Strategy 2 — VIX spike fade: too rare to backtest meaningfully, so list every historical
trigger date and estimate what the rules would have done.

Daily approximation of the live rules (intraday data for 2010+ is not freely available):
  trigger: VIX close >= 20% above the prior close, OR close > mean20 + 2.5 sd (prior 20 closes)
  confirm: VIX close at least 10% below the day high (SPY 30-minute-low check not reproducible daily)
  trade:   put debit spread on the implied future expiring 14-35 days out: long put at the
           forward, short put 4 points lower. Priced with Black-76 at an assumed VIX-option IV
           (default 110%, typical during spikes). Exits at each settle: +50% of max profit,
           -50% of the debit, 5 trading days, or the Monday before expiry.
  The Claude news check cannot be replayed; the 'news' column is a hand label where the
  cause is well known (ONGOING events would have been blocked)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from bot.analytics import black76

from .common import OUT, pct
from .vix_carry_bt import monday_before
from .vix_data import futures_history, index_history

KNOWN = {  # month -> likely news label (hand-labelled, for context only)
    "2010-05": "ONGOING (euro debt crisis / flash crash)", "2011-08": "ONGOING (US downgrade, euro crisis)",
    "2015-08": "ONE_OFF-ish (China devaluation)", "2016-06": "ONE_OFF (Brexit vote)",
    "2018-02": "ONE_OFF (Volmageddon, short-vol unwind)", "2018-10": "ONE_OFF (rates selloff)",
    "2018-12": "ONE_OFF (Fed / growth scare)", "2020-02": "ONGOING (COVID)", "2020-03": "ONGOING (COVID)",
    "2022-01": "ONE_OFF (Fed hawkish)", "2023-03": "ONGOING (bank failures: SVB)",
    "2024-08": "ONE_OFF (yen carry unwind, jobs report)", "2025-04": "ONGOING? (tariff escalation)",
}


def find_triggers(vix: pd.DataFrame, jump=0.20, z=2.5, lookback=20, retrace=0.10) -> pd.DataFrame:
    c = vix["close"]
    prev = c.shift(1)
    mu = c.shift(1).rolling(lookback).mean()
    sd = c.shift(1).rolling(lookback).std()
    # The live bot tests the CURRENT level (trigger and 10% retrace at the same moment), so the
    # daily proxy uses the close for the trigger and the high only for the retrace. (Cboe's
    # daily highs also contain stale opening prints, which would overstate triggers.)
    day_jump = c / prev - 1
    zs = (c - mu) / sd
    trig = (day_jump >= jump) | (zs > z)
    fall = 1 - c / vix["high"]
    out = pd.DataFrame({"prev_close": prev, "high": vix["high"], "close": c, "day_jump": day_jump,
                        "zscore": zs, "fall_from_high": fall, "confirmed": fall >= retrace})
    return out[trig.fillna(False)]


def simulate(d: pd.Timestamp, fut: pd.DataFrame, iv=1.10, width=4.0, tp=0.5, sl=0.5, max_days=5):
    f = fut[fut["date"] >= d]
    today = f[f["date"] == d]
    if today.empty:
        return None
    today = today.assign(dte=(pd.to_datetime(today["expiry"]) - d).dt.days)
    cands = today[(today["dte"] >= 14) & (today["dte"] <= 35)]
    if cands.empty:  # live trading has VIXW weeklies; the free futures data only has monthlies
        cands = today[(today["dte"] >= 14) & (today["dte"] <= 50)]
    if cands.empty:
        return None
    row = cands.iloc[(cands["dte"] - 24.5).abs().argmin()]
    exp, F0 = row["expiry"], float(row["settle"])
    K1 = round(F0)
    K2 = K1 - width
    price = lambda F, T: black76(F, K1, T, iv, "P") - black76(F, K2, T, iv, "P")
    debit = price(F0, row["dte"] / 365)
    path = f[f["expiry"] == exp].sort_values("date")
    days = 0
    for _, r in path.iterrows():
        if r["date"] == d:
            continue
        days += 1
        T = max((pd.Timestamp(exp) - r["date"]).days, 0) / 365
        v = price(float(r["settle"]), T)
        reason = None
        if v - debit >= tp * (width - debit):
            reason = "take_profit"
        elif debit - v >= sl * debit:
            reason = "stop_loss"
        elif days >= max_days:
            reason = "time_limit"
        elif r["date"].date() >= monday_before(exp):
            reason = "monday_before_expiry"
        if reason:
            return {"expiry": exp, "F_entry": F0, "F_exit": float(r["settle"]), "debit": debit, "exit_value": v,
                    "ret_on_risk": (v - debit) / debit, "days": days, "exit": reason}
    return None


def report(refresh=False) -> str:
    vix = index_history("VIX", refresh)
    vix = vix[vix.index >= "2010-01-01"]
    fut = futures_history(2010, refresh)
    trig = find_triggers(vix)
    rows = []
    busy_until = None   # live rule: no new spike trade while one is open
    for d, t in trig.iterrows():
        blocked = busy_until is not None and d <= busy_until
        sim = simulate(d, fut) if t["confirmed"] and not blocked else None
        if sim:
            busy_until = pd.Timestamp(d) + pd.tseries.offsets.BDay(sim["days"])
        rows.append({"date": d.date(), **t.to_dict(), **(sim or {}), "blocked_open_trade": blocked,
                     "news": KNOWN.get(d.strftime("%Y-%m"), "")})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "vix_spike_events.csv", index=False)
    lines = ["# Strategy 2 — VIX spike fade: historical trigger dates (2010-present)", "",
             f"{len(df)} trigger days; {int(df['confirmed'].sum())} also met the 10% retrace (daily approximation); "
             f"{int(df['blocked_open_trade'].sum())} skipped because a spike trade was already open.",
             f"Trigger mix: {int((df['day_jump'] >= 0.20).sum())} days hit the 20% jump rule; "
             f"{int(((df['day_jump'] < 0.20) & (df['zscore'] > 2.5)).sum())} fired on the 2.5-sd rule alone. "
             "The 2.5-sd rule fires often when VIX is calm (small sd), so the strategy is not as rare as the spec "
             "assumes. Consider requiring BOTH rules, or a minimum VIX level.", "",
             "P&L is a model estimate (Black-76 at 110% IV on the futures settle), as a return on the debit risked "
             "(1.5% of equity). Example: +60% = +0.9% of equity.", "",
             "| date | VIX prev → high → close | close chg | z | confirmed | exit | days | return on risk | news (hand label) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        ret = pct(r.get("ret_on_risk"), 0) if r.get("ret_on_risk") == r.get("ret_on_risk") and "ret_on_risk" in r else ""
        lines.append(f"| {r['date']} | {r['prev_close']:.1f} → {r['high']:.1f} → {r['close']:.1f} | "
                     f"{pct(r['day_jump'], 0)} | {r['zscore']:.1f} | {'yes' if r['confirmed'] else 'no'}{' (open trade)' if r['blocked_open_trade'] and r['confirmed'] else ''} | "
                     f"{r.get('exit', '') if isinstance(r.get('exit'), str) else ''} | "
                     f"{int(r['days']) if r.get('days') == r.get('days') and 'days' in r and pd.notna(r.get('days')) else ''} | "
                     f"{ret} | {r['news']} |")
    traded = df[df["confirmed"] & df.get("ret_on_risk", pd.Series(dtype=float)).notna()] if "ret_on_risk" in df else df.iloc[0:0]
    if len(traded):
        ongoing = traded["news"].str.startswith("ONGOING")
        lines += ["", f"Confirmed trades simulated: {len(traded)}. Win rate {pct((traded['ret_on_risk'] > 0).mean(), 0)}, "
                      f"mean return on risk {pct(traded['ret_on_risk'].mean(), 0)}.",
                  f"Excluding hand-labelled ONGOING events (what a working news filter would block): "
                  f"{(~ongoing).sum()} trades, mean {pct(traded.loc[~ongoing, 'ret_on_risk'].mean(), 0)}; "
                  f"ONGOING ones: {ongoing.sum()} trades, mean {pct(traded.loc[ongoing, 'ret_on_risk'].mean(), 0)}."]
    text = "\n".join(lines)
    (OUT / "vix_spike_events.md").write_text(text)
    return text
