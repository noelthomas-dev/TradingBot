"""Free Cboe historical data: VIX / VIX3M daily index history and VIX futures settlements.

Futures files:
  2013+:      https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_<expiry>.csv
  2004-2013:  https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_<M><YY>_VX.csv
"""
from __future__ import annotations

import io
import logging
from datetime import date, timedelta

import pandas as pd
import requests

from .common import CACHE

log = logging.getLogger("bt.vixdata")
UA = {"User-Agent": "Mozilla/5.0 (compatible; tradingbot-backtest/1.0)"}
MONTH_CODES = "FGHJKMNQUVXZ"
NEW_URL = "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{d}.csv"
OLD_URL = "https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_{m}{yy}_VX.csv"
IDX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv"

# Exchange holidays that moved a VIX settlement (Good Friday etc. shift the 3rd-Friday anchor).
KNOWN_EXPIRY_OVERRIDES = {}


def third_friday(y: int, m: int) -> date:
    d = date(y, m, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def vx_expiry(y: int, m: int) -> date:
    """VIX futures for month m settle on the Wednesday 30 days before the 3rd Friday of m+1."""
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return KNOWN_EXPIRY_OVERRIDES.get((y, m), third_friday(ny, nm) - timedelta(days=30))


def index_history(sym: str, refresh: bool = False) -> pd.DataFrame:
    path = CACHE / f"{sym}_History.csv"
    if refresh or not path.exists():
        r = requests.get(IDX_URL.format(sym=sym), headers=UA, timeout=30)
        r.raise_for_status()
        path.write_text(r.text)
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")[["open", "high", "low", "close"]].astype(float)


def _get(url: str) -> pd.DataFrame | None:
    try:
        r = requests.get(url, headers=UA, timeout=30)
        if r.status_code == 200 and r.text.startswith("Trade Date"):
            return pd.read_csv(io.StringIO(r.text))
    except requests.RequestException as e:
        log.warning("fetch %s failed: %s", url, e)
    return None


def _fetch_contract(y: int, m: int) -> pd.DataFrame | None:
    """New-format files only hold trading from 2013 on, so contracts expiring in 2013-2014
    also pull the archive file for their earlier history."""
    exp = vx_expiry(y, m)
    frames = []
    if exp >= date(2013, 1, 1):
        for k in (0, -1, 1, -2):
            d = exp + timedelta(days=k)
            df = _get(NEW_URL.format(d=d.isoformat()))
            if df is not None:
                df["expiry"] = d
                frames.append(df)
                exp = d
                break
    if exp < date(2015, 1, 1):
        df = _get(OLD_URL.format(m=MONTH_CODES[m - 1], yy=f"{y % 100:02d}"))
        if df is not None:
            df["expiry"] = exp
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def futures_history(start_year: int = 2010, refresh: bool = False) -> pd.DataFrame:
    """Long table: date, expiry, settle (settle falls back to close when 0)."""
    path = CACHE / "vx_futures.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["date"])
        df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
        last_exp = max(df["expiry"])
        if last_exp >= date.today() + timedelta(days=120):
            return df
    frames = []
    today = date.today()
    for y in range(start_year - 1, today.year + 2):
        for m in range(1, 13):
            if vx_expiry(y, m) < date(start_year, 1, 1) or vx_expiry(y, m) > today + timedelta(days=270):
                continue
            df = _fetch_contract(y, m)
            if df is None:
                log.warning("no data for VX %d-%02d", y, m)
                continue
            frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw.columns = [c.strip() for c in raw.columns]
    raw["date"] = pd.to_datetime(raw["Trade Date"], format="mixed")
    settle = pd.to_numeric(raw["Settle"], errors="coerce")
    close = pd.to_numeric(raw["Close"], errors="coerce")
    raw["settle"] = settle.where(settle > 0, close)
    out = raw[raw["settle"] > 0][["date", "expiry", "settle"]].drop_duplicates(["date", "expiry"])
    out = out.sort_values(["date", "expiry"])
    out.to_csv(path, index=False)
    return out
