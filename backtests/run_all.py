"""Run backtests: python -m bot backtest [all|vix-carry|qqq|spike-events|combined]"""
from __future__ import annotations

import pandas as pd

from .common import OUT, metrics, num, pct


def combined(vix_curve: pd.Series, qqq_curve: pd.Series) -> str:
    """Strategies 1 + 3 on one account: both size off the same equity, so daily returns add."""
    a = vix_curve.pct_change()
    b = qqq_curve.pct_change()
    a.index, b.index = pd.to_datetime(a.index), pd.to_datetime(b.index)
    df = pd.concat([a.rename("vix"), b.rename("qqq")], axis=1).dropna()
    combo = 100_000 * (1 + df["vix"] + df["qqq"]).cumprod()
    lines = ["# Combined backtest — Strategy 1 + Strategy 3", "",
             f"Overlap {df.index[0].date()} → {df.index[-1].date()}. Daily return correlation: {df.corr().iloc[0, 1]:.2f}", "",
             "| | CAGR | Sharpe | Max DD | Worst month |", "|---|---|---|---|---|"]
    for name, s in [("VIX carry", 100_000 * (1 + df["vix"]).cumprod()), ("QQQ Noise Area", 100_000 * (1 + df["qqq"]).cumprod()),
                    ("Combined", combo)]:
        m = metrics(s)
        lines.append(f"| {name} | {pct(m['cagr'])} | {num(m['sharpe'])} | {pct(m['max_dd'])} | {pct(m['worst_month'])} |")
    text = "\n".join(lines)
    (OUT / "combined.md").write_text(text)
    return text


def main(which: str = "all", refresh: bool = False):
    out = []
    vix_curve = qqq_curve = None
    if which in ("all", "vix-carry", "combined"):
        from .vix_carry_bt import report as vr
        t, vix_curve = vr(refresh)
        out.append(t)
    if which in ("all", "spike-events"):
        from .spike_events import report as sr
        out.append(sr(refresh))
    if which in ("all", "qqq", "combined"):
        from .qqq_bt import report as qr
        try:
            t, qqq_curve = qr(refresh)
            out.append(t)
        except Exception as e:
            out.append(f"# Strategy 3 — QQQ\n\nSKIPPED: {e}\n(Needs ALPACA keys in .env to download 1-minute bars.)")
    if vix_curve is not None and qqq_curve is not None:
        out.append(combined(vix_curve, qqq_curve))
    text = "\n\n---\n\n".join(out)
    (OUT / "REPORT.md").write_text(text)
    print(text)
    print(f"\nSaved to {OUT}")
