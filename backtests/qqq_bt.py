"""Strategy 3 backtest — QQQ "Noise Area" intraday momentum on Alpaca 1-minute bars (2016-present).

Matches the live rules: sigma per minute-of-day from the prior N days, boundaries from
max/min(open, prev close), checks every K minutes starting 30 minutes after the open,
trailing stop max(UB, VWAP) / min(LB, VWAP), flat at 2 minutes before the close.
Decision on the close of the bar ending at the check time; fill at the NEXT bar's open.
Costs per share per side: $0.001 slippage + half the bid-ask spread (config).
Sizing: (equity × 2%) / (14-day daily vol × price), max 2x, halved when the prior day's
VIX/VIX3M > 1.0 (if VIX data is available)."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from bot.analytics import noise_signal

from .common import CACHE, OUT, md_table, metrics, num, pct, yearly_table

log = logging.getLogger("bt.qqq")


# =========================================================================== data
def load_minutes(symbol: str, start: str = "2016-01-01", refresh: bool = False, cfg=None) -> pd.DataFrame:
    """Alpaca 1-minute bars, regular session only, cached per year in backtests/cache."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical.stock import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    from bot.config import load_config
    cfg = cfg or load_config()
    client = StockHistoricalDataClient(cfg.secrets.alpaca_key, cfg.secrets.alpaca_secret)
    frames = []
    y0, y1 = int(start[:4]), date.today().year
    for y in range(y0, y1 + 1):
        path = CACHE / f"{symbol}_1min_{y}.csv.gz"
        if path.exists() and not refresh and y < y1:
            frames.append(pd.read_csv(path, index_col=0, parse_dates=True))
            continue
        parts = []
        for m in range(1, 13):
            s = datetime(y, m, 1)
            e = datetime(y + (m == 12), m % 12 + 1, 1)
            if s.date() > date.today():
                break
            for feed in (DataFeed.SIP, DataFeed.IEX):
                try:
                    df = client.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Minute,
                                                                start=s, end=e, feed=feed,
                                                                adjustment=Adjustment.ALL)).df
                    break
                except Exception as ex:  # SIP not on the plan, or too recent
                    log.warning("%s %d-%02d feed %s failed: %s", symbol, y, m, feed, ex)
                    df = pd.DataFrame()
            if df.empty:
                continue
            df = df.xs(symbol, level=0) if isinstance(df.index, pd.MultiIndex) else df
            parts.append(df[["open", "high", "low", "close", "volume"]])
            log.info("%s %d-%02d: %d bars", symbol, y, m, len(df))
        if parts:
            ydf = pd.concat(parts)
            ydf.index = pd.to_datetime(ydf.index, utc=True).tz_convert("America/New_York")
            ydf.to_csv(path)
            frames.append(ydf)
    out = pd.concat(frames)
    out.index = pd.to_datetime(out.index, utc=True).tz_convert("America/New_York")
    out = out[~out.index.duplicated()].sort_index()
    t = out.index.hour * 60 + out.index.minute
    return out[(t >= 570) & (t < 960)]


# =========================================================================== prep
@dataclass
class DayData:
    days: list
    opens_day: np.ndarray        # (D,) session open price
    o: np.ndarray                # (D, 390) bar opens
    c: np.ndarray                # (D, 390) bar closes
    vwap: np.ndarray             # (D, 390) cumulative VWAP through bar
    n: np.ndarray                # (D,) bars in the session (390, or ~210 on early closes)
    close: np.ndarray            # (D,) last close of the session
    moves: np.ndarray            # (D, 390) |close/open - 1|


def prepare(bars: pd.DataFrame) -> DayData:
    days, op, O, C, V, N, CL = [], [], [], [], [], [], []
    for d, g in bars.groupby(bars.index.date):
        idx = (g.index.hour * 60 + g.index.minute - 570).values
        o, c = np.full(390, np.nan), np.full(390, np.nan)
        o[idx], c[idx] = g["open"].values, g["close"].values
        tp = ((g["high"] + g["low"] + g["close"]) / 3).values
        vol = g["volume"].values.astype(float)
        vw = np.full(390, np.nan)
        cv = np.cumsum(vol)
        vw[idx] = np.where(cv > 0, np.cumsum(tp * vol) / np.maximum(cv, 1e-9), tp)
        n = int(idx.max()) + 1
        # forward-fill missing minutes inside the session
        c = pd.Series(c).ffill().values
        o = pd.Series(o).fillna(pd.Series(c)).values
        vw = pd.Series(vw).ffill().values
        if n < 180 or np.isnan(c[0]):
            continue
        days.append(d)
        op.append(float(g["open"].iloc[0]))
        O.append(o), C.append(c), V.append(vw), N.append(n), CL.append(c[n - 1])
    op = np.array(op)
    C = np.array(C)
    moves = np.abs(C / op[:, None] - 1)
    for i, n in enumerate(N):
        moves[i, n:] = np.nan
    return DayData(days, op, np.array(O), C, np.array(V), np.array(N), np.array(CL), moves)


def sigma_matrix(dd: DayData, lookback: int) -> np.ndarray:
    """sigma[d, t] = mean over the PRIOR `lookback` days (no look-ahead)."""
    df = pd.DataFrame(dd.moves)
    return df.rolling(lookback, min_periods=max(lookback // 2, 2)).mean().shift(1).values


# =========================================================================== sim
@dataclass
class BtParams:
    lookback: int = 14
    check_every: int = 30
    target_vol: float = 0.02
    vol_lookback: int = 14
    max_leverage: float = 2.0
    slippage: float = 0.001
    half_spread: float = 0.005
    halve_ratio: float = 1.0


def simulate(dd: DayData, p: BtParams, vix_ratio: pd.Series | None = None, equity0: float = 100_000.0):
    sig = sigma_matrix(dd, p.lookback)
    rets = pd.Series(dd.close).pct_change()
    vol = rets.rolling(p.vol_lookback).std().shift(1).values   # known at the open
    cost = p.slippage + p.half_spread
    eq = equity0
    curve, trades = {}, []
    ratio_prev = None
    if vix_ratio is not None:
        vr = vix_ratio.copy()
        vr.index = pd.to_datetime(vr.index).date
        ratio_prev = vr.shift(1).reindex(dd.days).values
    for i, d in enumerate(dd.days):
        if i == 0 or np.isnan(sig[i]).all() or not (vol[i] > 0):
            curve[d] = eq
            continue
        n = int(dd.n[i])
        prev_close = dd.close[i - 1]
        up = max(dd.opens_day[i], prev_close) * (1 + sig[i])
        lo = min(dd.opens_day[i], prev_close) * (1 - sig[i])
        halve = ratio_prev is not None and ratio_prev[i] == ratio_prev[i] and ratio_prev[i] > p.halve_ratio
        pos, shares, entry_px, day_pnl = 0, 0, 0.0, 0.0
        flat_bar = n - 3            # bar closing 2 minutes before the close (14:58 CT)
        checks = [t for t in range(30, flat_bar, 1) if t % p.check_every == 0]
        for t in checks:
            k = t - 1
            if np.isnan(up[k]):
                continue
            price = dd.c[i, k]
            target = noise_signal(pos, price, up[k], lo[k], dd.vwap[i, k])
            if target == pos:
                continue
            fill = dd.o[i, t]
            if pos != 0:          # exit
                pnl = pos * shares * (fill - entry_px) - shares * cost * 2
                day_pnl += pnl
                trades.append({"date": d, "side": pos, "shares": shares, "entry": entry_px, "exit": fill,
                               "pnl": pnl, "notional": shares * entry_px})
                pos, shares = 0, 0
            if target != 0:
                sh = eq * p.target_vol / (vol[i] * fill)
                sh = min(sh, p.max_leverage * eq / fill)
                if halve:
                    sh /= 2
                shares = math.floor(sh)
                if shares > 0:
                    pos, entry_px = target, fill
        if pos != 0:
            fill = dd.c[i, flat_bar]
            pnl = pos * shares * (fill - entry_px) - shares * cost * 2
            day_pnl += pnl
            trades.append({"date": d, "side": pos, "shares": shares, "entry": entry_px, "exit": fill,
                           "pnl": pnl, "notional": shares * entry_px})
        eq += day_pnl
        curve[d] = eq
    return pd.Series(curve), pd.DataFrame(trades)


def trade_stats(trades: pd.DataFrame, years: float) -> dict:
    if trades.empty:
        return {"win_rate": np.nan, "avg_pnl": np.nan, "avg_bps": np.nan, "trades_per_year": 0}
    return {"win_rate": (trades["pnl"] > 0).mean(), "avg_pnl": trades["pnl"].mean(),
            "avg_bps": (trades["pnl"] / trades["notional"]).mean() * 1e4, "trades_per_year": len(trades) / years}


def summary_row(curve, trades) -> dict:
    m = metrics(curve)
    years = max((pd.Timestamp(curve.index[-1]) - pd.Timestamp(curve.index[0])).days / 365.25, 1e-9)
    return m | trade_stats(trades, years)


def overfit_check(grid: pd.DataFrame, spec="14d/30m") -> tuple[bool, str]:
    s = grid["sharpe"]
    spec_s = s.loc[spec]
    others = s.drop(index=spec)
    good = (others >= 0.5 * spec_s).mean() if spec_s > 0 else (others > 0).mean()
    flag = spec_s > 0 and good < 0.5
    msg = (f"spec setting Sharpe {spec_s:.2f}; {good:.0%} of the other 8 settings reach at least half of it; "
           f"median Sharpe across the grid {s.median():.2f}.")
    return flag, ("⚠️ OVERFITTING FLAG: results depend on one exact setting. " if flag else "No overfitting flag: ") + msg


def walk_forward(curves: dict, first_test_year: int) -> tuple[pd.Series, dict]:
    """Pick the grid setting with the best Sharpe on all PRIOR years, use it for the next year."""
    rets = {k: c.pct_change().fillna(0) for k, c in curves.items()}
    idx = pd.to_datetime(next(iter(rets.values())).index)
    out, choices = [], {}
    for y in sorted(set(idx.year)):
        if y < first_test_year:
            continue
        def sh(k):
            r = rets[k][pd.to_datetime(rets[k].index).year < y]
            return r.mean() / r.std() if r.std() > 0 else -9
        best = max(rets, key=sh)
        choices[y] = best
        r = rets[best][pd.to_datetime(rets[best].index).year == y]
        out.append(r)
    r = pd.concat(out)
    return 100_000 * (1 + r).cumprod(), choices


def report(refresh: bool = False, cfg=None, bars_override: dict | None = None) -> tuple[str, pd.Series]:
    from bot.config import load_config
    cfg = cfg or load_config()
    bc = cfg["backtest"]
    bars = bars_override or {s: load_minutes(s, bc["start"], refresh, cfg) for s in ("QQQ", "SPY")}
    try:
        from .vix_data import index_history
        ratio = index_history("VIX")["close"] / index_history("VIX3M")["close"]
    except Exception:
        ratio = None
    dd = {s: prepare(b) for s, b in bars.items()}
    base = BtParams(slippage=bc["slippage_per_share"])
    res = {}
    for s in dd:
        p = BtParams(**{**base.__dict__, "half_spread": bc["half_spread"].get(s, 0.005)})
        res[s] = simulate(dd[s], p, ratio)
    qc, qt = res["QQQ"]
    lines = ["# Strategy 3 — QQQ Noise Area momentum", "",
             f"Data: {dd['QQQ'].days[0]} → {dd['QQQ'].days[-1]} ({len(dd['QQQ'].days)} sessions). "
             f"Costs: ${bc['slippage_per_share']}/share + half-spread ${bc['half_spread']['QQQ']}/share, each side. "
             "Fills at the next bar's open after each check.", "",
             "| | CAGR | Sharpe | Max DD | Win rate | Avg $/trade | Avg bps/trade | Trades/yr |", "|---|---|---|---|---|---|---|---|"]
    for name, (c, t) in [("QQQ Noise Area", res["QQQ"]), ("SPY Noise Area", res["SPY"])]:
        r = summary_row(c, t)
        lines.append(f"| {name} | {pct(r['cagr'])} | {num(r['sharpe'])} | {pct(r['max_dd'])} | {pct(r['win_rate'])} | "
                     f"{num(r['avg_pnl'])} | {num(r['avg_bps'], 1)} | {r['trades_per_year']:.0f} |")
    q = pd.Series(dd["QQQ"].close, index=dd["QQQ"].days)
    bh = metrics(100_000 * q / q.iloc[0])
    lines.append(f"| QQQ buy & hold | {pct(bh['cagr'])} | {num(bh['sharpe'])} | {pct(bh['max_dd'])} | | | | |")
    yt = yearly_table(qc)
    if not qt.empty:
        qt["year"] = pd.to_datetime(qt["date"]).dt.year
        g = qt.groupby("year")
        yt["trades"] = g.size()
        yt["win_rate"] = g["pnl"].apply(lambda x: (x > 0).mean())
        yt["avg_$"] = g["pnl"].mean()
    yq = q.groupby(pd.to_datetime(q.index).year).apply(lambda s: s.iloc[-1]).pct_change()
    yt["QQQ_B&H"] = yq
    lines += ["", "## By year (QQQ)", "", md_table(yt, {"return": pct, "max_dd": pct, "win_rate": pct, "QQQ_B&H": pct,
                                                        "trades": lambda v: f"{v:.0f}" if v == v else ""}), ""]
    # sensitivity grid
    rows, curves = [], {}
    for L in bc["sensitivity"]["lookbacks"]:
        for K in bc["sensitivity"]["check_minutes"]:
            p = BtParams(**{**base.__dict__, "lookback": L, "check_every": K, "half_spread": bc["half_spread"]["QQQ"]})
            c, t = simulate(dd["QQQ"], p, ratio)
            curves[f"{L}d/{K}m"] = c
            r = summary_row(c, t)
            rows.append({"setting": f"{L}d/{K}m", "cagr": r["cagr"], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
                         "trades_per_year": r["trades_per_year"]})
    grid = pd.DataFrame(rows).set_index("setting")
    flag, msg = overfit_check(grid)
    lines += ["## Sensitivity (lookback days, check minutes)", "",
              md_table(grid, {"cagr": pct, "max_dd": pct, "trades_per_year": lambda v: f"{v:.0f}"}), "", msg, ""]
    first_test = pd.to_datetime(dd["QQQ"].days[0]).year + 2
    wf, choices = walk_forward(curves, first_test)
    wm = metrics(wf)
    lines += ["## Walk-forward (setting chosen on prior years only, applied to the next year)", "",
              f"- Choices: {choices}",
              f"- Out-of-sample {wf.index[0]} → {wf.index[-1]}: CAGR {pct(wm['cagr'])} | Sharpe {num(wm['sharpe'])} | "
              f"Max DD {pct(wm['max_dd'])}"]
    text = "\n".join(lines)
    (OUT / "qqq_noise.md").write_text(text)
    qc.to_csv(OUT / "qqq_equity.csv")
    qt.to_csv(OUT / "qqq_trades.csv", index=False)
    return text, qc
