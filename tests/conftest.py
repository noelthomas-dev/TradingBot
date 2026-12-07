import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.config import Config, Secrets  # noqa: E402
from bot.db import DB  # noqa: E402
from bot.timeutil import CT, Session  # noqa: E402


@pytest.fixture
def cfg():
    raw = yaml.safe_load((ROOT / "config.yaml").read_text())
    return Config(raw=raw, secrets=Secrets())


@pytest.fixture
def db():
    return DB(":memory:")


def make_session(d=date(2026, 12, 8), close_hour=15):
    return Session(d, datetime(d.year, d.month, d.day, 8, 30, tzinfo=CT),
                   datetime(d.year, d.month, d.day, close_hour, 0, tzinfo=CT))


@pytest.fixture
def session():
    return make_session()
