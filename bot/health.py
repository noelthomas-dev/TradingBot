"""Data-source health, heartbeat, and the standalone heartbeat watchdog."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from .db import DB

log = logging.getLogger("health")


class DataHealth:
    """Records successes/failures per source. `failing_too_long()` returns sources failing
    for more than N minutes that have not been alerted yet (alert once per outage)."""

    def __init__(self, db: DB, alert_minutes: int = 15, now=None):
        self.db = db
        self.alert_minutes = alert_minutes
        self._now = now or (lambda: datetime.now(timezone.utc))

    def record(self, source: str, ok: bool, err: str | None = None) -> None:
        key = f"health:{source}"
        st = self.db.get(key) or {}
        now = self._now().isoformat()
        if ok:
            if st.get("first_fail"):
                log.info("data source %s recovered", source)
            st = {"last_ok": now}
        else:
            st.setdefault("first_fail", now)
            st["last_err"] = (err or "")[:300]
        self.db.set(key, st)

    def failing_too_long(self) -> list[tuple[str, str]]:
        out = []
        for row in self.db.query("SELECT key, value FROM kv WHERE key LIKE 'health:%'"):
            import json
            st = json.loads(row["value"])
            ff = st.get("first_fail")
            if not ff or st.get("alerted"):
                continue
            if self._now() - datetime.fromisoformat(ff) >= timedelta(minutes=self.alert_minutes):
                st["alerted"] = True
                self.db.set(row["key"], st)
                out.append((row["key"].split(":", 1)[1], st.get("last_err", "")))
        return out


def beat(db: DB) -> None:
    db.set("heartbeat", datetime.now(timezone.utc).isoformat())


def heartbeat_age_minutes(db: DB) -> float | None:
    hb = db.get("heartbeat")
    if not hb:
        return None
    return (datetime.now(timezone.utc) - datetime.fromisoformat(hb)).total_seconds() / 60
