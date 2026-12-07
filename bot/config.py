"""Configuration: config.yaml for thresholds, environment / .env for secrets only."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
PAPER_URL = "https://paper-api.alpaca.markets"

STRATEGY_PREFIX = {"VIXA": "VIXA-", "VIXB": "VIXB-", "QQQ": "QQQ-"}
STRATEGY_NAMES = {"VIXA": "VIX Carry", "VIXB": "VIX Spike", "QQQ": "QQQ Momentum"}


class ConfigError(RuntimeError):
    pass


@dataclass
class Secrets:
    alpaca_key: str = ""
    alpaca_secret: str = ""
    alpaca_base_url: str = PAPER_URL
    anthropic_key: str = ""
    telegram_token: str = ""
    telegram_chat_id: str = ""
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    smtp_user: str = ""
    smtp_password: str = ""
    alert_email_to: str = ""

    def __repr__(self) -> str:  # never leak secrets into logs
        return "Secrets(<redacted>)"


@dataclass
class Config:
    raw: dict[str, Any]
    secrets: Secrets = field(repr=False, default_factory=Secrets)

    def __getitem__(self, k):
        return self.raw[k]

    def get(self, k, default=None):
        return self.raw.get(k, default)

    def strat(self, name: str) -> dict:
        return self.raw["strategies"][name]

    @property
    def tz(self) -> str:
        return self.raw.get("timezone", "America/Chicago")

    def path(self, key: str) -> Path:
        p = Path(self.raw[key])
        return p if p.is_absolute() else ROOT / p


def load_secrets() -> Secrets:
    load_dotenv(ROOT / ".env", override=False)
    e = os.environ.get
    return Secrets(
        alpaca_key=e("ALPACA_API_KEY", ""),
        alpaca_secret=e("ALPACA_SECRET_KEY", ""),
        alpaca_base_url=e("ALPACA_BASE_URL", PAPER_URL).rstrip("/"),
        anthropic_key=e("ANTHROPIC_API_KEY", ""),
        telegram_token=e("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=e("TELEGRAM_CHAT_ID", ""),
        smtp_host=e("SMTP_HOST", "smtp.gmail.com"),
        smtp_port=int(e("SMTP_PORT", "465") or 465),
        smtp_user=e("SMTP_USER", ""),
        smtp_password=e("SMTP_APP_PASSWORD", ""),
        alert_email_to=e("ALERT_EMAIL_TO", ""),
    )


def assert_paper(base_url: str, cfg_paper_url: str = PAPER_URL) -> None:
    """Refuse to run against anything except Alpaca's paper endpoint."""
    norm = (base_url or "").strip().rstrip("/")
    if norm.endswith("/v2"):
        norm = norm[:-3]
    if norm != PAPER_URL or cfg_paper_url.rstrip("/") != PAPER_URL:
        raise ConfigError(
            f"Refusing to start: ALPACA_BASE_URL must be {PAPER_URL} (paper trading only)."
        )


def load_config(path: str | Path | None = None, require_secrets: bool = True) -> Config:
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p) as f:
        raw = yaml.safe_load(f)
    secrets = load_secrets()
    assert_paper(secrets.alpaca_base_url, raw["alpaca"]["paper_base_url"])
    if require_secrets and not (secrets.alpaca_key and secrets.alpaca_secret):
        raise ConfigError("ALPACA_API_KEY / ALPACA_SECRET_KEY missing from .env")
    return Config(raw=raw, secrets=secrets)


class RedactingFilter(logging.Filter):
    """Belt-and-braces: scrub any secret value that sneaks into a log record."""

    def __init__(self, secrets: Secrets):
        super().__init__()
        self.values = [v for v in (
            secrets.alpaca_key, secrets.alpaca_secret, secrets.anthropic_key,
            secrets.telegram_token, secrets.smtp_password,
        ) if v and len(v) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        if self.values:
            msg = record.getMessage()
            for v in self.values:
                if v in msg:
                    msg = msg.replace(v, "***")
            record.msg, record.args = msg, ()
        return True


def setup_logging(cfg: Config) -> None:
    from logging.handlers import RotatingFileHandler

    log_dir = cfg.path("log_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    redact = RedactingFilter(cfg.secrets)
    for h in (logging.StreamHandler(), RotatingFileHandler(log_dir / "bot.log", maxBytes=10_000_000, backupCount=10)):
        h.setFormatter(fmt)
        h.addFilter(redact)
        root.addHandler(h)
    for noisy in ("urllib3", "httpx", "httpcore", "apscheduler.executors", "yfinance", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
