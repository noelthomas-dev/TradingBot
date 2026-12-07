"""Telegram Bot API notifier (plain HTTPS) with Gmail SMTP fallback, plus a long-polling
command listener for /status /pause /resume that only answers TELEGRAM_CHAT_ID."""
from __future__ import annotations

import logging
import smtplib
import threading
import time
from email.message import EmailMessage

import requests

from .config import Secrets

log = logging.getLogger("notify")
API = "https://api.telegram.org/bot{token}/{method}"


class Notifier:
    def __init__(self, secrets: Secrets, session: requests.Session | None = None):
        self.s = secrets
        self.http = session or requests.Session()

    # -------------------------------------------------------------- telegram
    def _tg(self, method: str, timeout: int = 15, **params):
        if not self.s.telegram_token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN not set")
        r = self.http.post(API.format(token=self.s.telegram_token, method=method), json=params, timeout=timeout)
        data = r.json() if r.content else {}
        if r.status_code != 200 or not data.get("ok"):
            # never include the URL (it contains the token) in the error
            raise RuntimeError(f"telegram {method} failed: HTTP {r.status_code} {data.get('description', '')}")
        return data["result"]

    def send(self, text: str, alert: bool = False) -> bool:
        if alert and not text.startswith("🚨"):
            text = "🚨 " + text
        try:
            for chunk in [text[i:i + 4000] for i in range(0, len(text), 4000)] or [""]:
                self._tg("sendMessage", chat_id=self.s.telegram_chat_id, text=chunk,
                         disable_web_page_preview=True)
            return True
        except Exception as e:
            log.error("Telegram failed (%s); falling back to email", e)
            return self.email(("ALERT: " if alert else "") + text.splitlines()[0][:80], text)

    def alert(self, text: str) -> bool:
        log.warning("ALERT: %s", text)
        return self.send(text, alert=True)

    # -------------------------------------------------------------- email
    def email(self, subject: str, body: str) -> bool:
        s = self.s
        if not (s.smtp_user and s.smtp_password and s.alert_email_to):
            log.error("email fallback not configured; message lost: %s", subject)
            return False
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = f"[tradingbot] {subject}", s.smtp_user, s.alert_email_to
        msg.set_content(body)
        try:
            if int(s.smtp_port) == 465:
                with smtplib.SMTP_SSL(s.smtp_host, s.smtp_port, timeout=20) as smtp:
                    smtp.login(s.smtp_user, s.smtp_password)
                    smtp.send_message(msg)
            else:
                with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=20) as smtp:
                    smtp.starttls()
                    smtp.login(s.smtp_user, s.smtp_password)
                    smtp.send_message(msg)
            log.info("sent email fallback: %s", subject)
            return True
        except Exception as e:
            log.error("email fallback failed: %s", type(e).__name__)
            return False

    # -------------------------------------------------------------- commands
    def start_command_listener(self, handlers: dict, stop: threading.Event) -> threading.Thread | None:
        """handlers: {"/status": fn() -> str, ...}. Messages from other chats are ignored."""
        if not (self.s.telegram_token and self.s.telegram_chat_id):
            log.warning("Telegram not configured; command listener disabled")
            return None

        def loop():
            offset = None
            while not stop.is_set():
                try:
                    params = {"timeout": 25, "allowed_updates": ["message"]}
                    if offset is not None:
                        params["offset"] = offset
                    updates = self._tg("getUpdates", timeout=35, **params)
                    for u in updates:
                        offset = u["update_id"] + 1
                        self.handle_update(u, handlers)
                except Exception as e:
                    log.warning("telegram poll error: %s", e)
                    stop.wait(10)

        t = threading.Thread(target=loop, name="telegram-commands", daemon=True)
        t.start()
        return t

    def handle_update(self, update: dict, handlers: dict) -> str | None:
        msg = update.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        if chat_id != str(self.s.telegram_chat_id):
            return None  # ignore everyone else, silently
        cmd = (msg.get("text") or "").strip().split()[0].split("@")[0].lower() if msg.get("text") else ""
        fn = handlers.get(cmd)
        if not fn:
            reply = "Commands: /status /pause /resume"
        else:
            try:
                reply = fn()
            except Exception as e:
                log.exception("command %s failed", cmd)
                reply = f"{cmd} failed: {e}"
        self.send(reply)
        return reply
