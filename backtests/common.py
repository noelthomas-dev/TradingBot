"""Backtest utilities: performance metrics, data cache, report formatting."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "backtests" / "cache"
OUT = ROOT / "backtests" / "output"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def metrics(equity: pd.Series, periods: int = 252) -> dict:
    """equity: daily equity curve indexed by date."""
    eq = equity.dropna()
    if len(eq) < 2:
        return {"cagr": np.nan, "sharpe": np.nan, "max_dd": np.nan, "worst_month": np.nan, "total": np.nan}
    r = eq.pct_change().dropna()
    years = max((pd.Timestamp(eq.index[-1]) - pd.Timestamp(eq.index[0])).days / 365.25, 1e-9)
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    sharpe = r.mean() / r.std(ddof=1) * math.sqrt(periods) if r.std(ddof=1) > 0 else np.nan
    dd = eq / eq.cummax() - 1
    m = eq.copy()
    m.index = pd.to_datetime(m.index)
    monthly = m.resample("ME").last().pct_change()
    first_month = m.resample("ME").last().iloc[0] / eq.iloc[0] - 1
    monthly.iloc[0] = first_month
    return {"cagr": cagr, "sharpe": sharpe, "max_dd": dd.min(), "worst_month": monthly.min(),
            "worst_month_date": monthly.idxmin().strftime("%Y-%m") if monthly.notna().any() else None,
            "total": eq.iloc[-1] / eq.iloc[0] - 1}


def window_stats(equity: pd.Series, start: str, end: str) -> dict:
    e = equity.copy()
    e.index = pd.to_datetime(e.index)
    prev = e[e.index < start]
    w = e[(e.index >= start) & (e.index <= end)]
    if w.empty:
        return {"return": np.nan, "max_dd": np.nan}
    base = prev.iloc[-1] if len(prev) else w.iloc[0]
    path = pd.concat([pd.Series([base]), w.reset_index(drop=True)])
    return {"return": w.iloc[-1] / base - 1, "max_dd": (path / path.cummax() - 1).min()}


def yearly_table(equity: pd.Series) -> pd.DataFrame:
    e = equity.copy()
    e.index = pd.to_datetime(e.index)
    rows = []
    for y, g in e.groupby(e.index.year):
        prev = e[e.index.year < y]
        base = prev.iloc[-1] if len(prev) else g.iloc[0]
        r = pd.concat([pd.Series([base]), g.reset_index(drop=True)]).pct_change().dropna()
        rows.append({"year": y, "return": g.iloc[-1] / base - 1,
                     "sharpe": r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else np.nan,
                     "max_dd": (g / np.maximum.accumulate(np.r_[base, g.values])[1:] - 1).min()})
    return pd.DataFrame(rows).set_index("year")


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = [str(idx)] + [fmt.get(c, lambda v: v if isinstance(v, str) else num(v))(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
