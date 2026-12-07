"""Time helpers. Everything is US Central; sessions come from Alpaca's market calendar."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

CT = ZoneInfo("America/Chicago")
ET = ZoneInfo("America/New_York")


def now_ct() -> datetime:
    return datetime.now(CT)


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


@dataclass(frozen=True)
class Session:
    day: date
    open: datetime   # tz-aware CT
    close: datetime  # tz-aware CT

    @property
    def early_close(self) -> bool:
        return self.close.astimezone(ET).time() < time(16, 0)

    def minutes_since_open(self, t: datetime) -> float:
        return (t - self.open).total_seconds() / 60

    def minutes_to_close(self, t: datetime) -> float:
        return (self.close - t).total_seconds() / 60


class MarketCalendar:
    """Wraps Alpaca's calendar (holidays + early closes). `fetch(start, end)` returns
    objects with .date, .open, .close (naive ET datetimes, as alpaca-py returns them)."""

    def __init__(self, fetch):
        self._fetch = fetch
        self._cache: dict[date, Session] = {}
        self._loaded: tuple[date, date] | None = None

    def _ensure(self, d: date) -> None:
        if self._loaded and self._loaded[0] <= d <= self._loaded[1]:
            return
        start, end = d - timedelta(days=60), d + timedelta(days=60)
        for c in self._fetch(start, end):
            o, cl = c.open, c.close
            if o.tzinfo is None:
                o, cl = o.replace(tzinfo=ET), cl.replace(tzinfo=ET)
            self._cache[c.date] = Session(c.date, o.astimezone(CT), cl.astimezone(CT))
        self._loaded = (start, end)

    def session(self, d: date) -> Session | None:
        self._ensure(d)
        return self._cache.get(d)

    def is_trading_day(self, d: date) -> bool:
        return self.session(d) is not None

    def trading_days(self, start: date, end: date) -> list[date]:
        out, d = [], start
        while d <= end:
            if self.is_trading_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out

    def prev_trading_day(self, d: date) -> date:
        x = d - timedelta(days=1)
        while not self.is_trading_day(x):
            x -= timedelta(days=1)
        return x

    def add_trading_days(self, d: date, n: int) -> date:
        x, k = d, 0
        while k < n:
            x += timedelta(days=1)
            if self.is_trading_day(x):
                k += 1
        return x

    def last_exit_day(self, expiry: date) -> date:
        """VIX options settle Wednesday AM: the last day to hold is the Monday before
        (or the trading day before it if Monday is a holiday)."""
        return last_exit_day(expiry, self.is_trading_day)


def last_exit_day(expiry: date, is_trading_day) -> date:
    target = expiry - timedelta(days=2)  # Wed -> Mon
    while not is_trading_day(target):
        target -= timedelta(days=1)
    return target


def flatten_time(session: Session, hhmm: str = "14:58") -> datetime:
    """QQQ flatten time: 14:58 CT on a normal day; the same offset before an early close."""
    t = parse_hhmm(hhmm)
    normal_close = session.close.replace(hour=15, minute=0, second=0, microsecond=0)
    offset = normal_close - session.close.replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
    return session.close - offset
