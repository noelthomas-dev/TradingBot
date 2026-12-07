"""Claude news check for the VIX spike fade: is the shock ONE_OFF or ONGOING?
Asked N times (default 3); proceed only if every answer is ONE_OFF. Every answer is logged.
Any error, refusal or unparseable answer counts as a non-ONE_OFF vote (fail safe)."""
from __future__ import annotations

import json
import logging
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from .db import DB, utcnow

log = logging.getLogger("news")

SYSTEM = (
    "You are a risk analyst for a volatility trading desk. The VIX index just spiked. "
    "Using ONLY the headlines provided, classify the shock that caused it.\n"
    "ONE_OFF: a self-contained event whose information is now priced: a data release "
    "(CPI, jobs), a single headline, a Fed remark, an earnings miss, a one-time policy surprise.\n"
    "ONGOING: a developing situation that can keep producing bad news: a bank failure or "
    "credit event, a war or military escalation, a pandemic, a spreading financial crisis, "
    "contagion, a disorderly market breakdown.\n"
    "If the headlines are ambiguous, contradictory or insufficient, answer ONGOING with low "
    "confidence. Confidence is a number from 0 to 1. Keep the reason to one or two sentences."
)


class NewsVerdict(BaseModel):
    label: Literal["ONE_OFF", "ONGOING"]
    confidence: float = Field(ge=0, le=1)
    reason: str


def _format(headlines: list[dict]) -> str:
    if not headlines:
        return "(no headlines in the last 6 hours)"
    return "\n".join(f"- [{h.get('ts', '')}] {h.get('headline', '')}"
                     + (f" — {h['summary'][:200]}" if h.get("summary") else "") for h in headlines[:60])


class NewsClassifier:
    def __init__(self, api_key: str, db: DB, model: str = "claude-opus-5-5", votes: int = 3):
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else None
        self.db, self.model, self.votes = db, model, votes

    def ask_once(self, headlines: list[dict], vix_context: dict) -> NewsVerdict | None:
        if self.client is None:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        user = (f"VIX context: {json.dumps(vix_context, default=str)}\n\n"
                f"Headlines from the last 6 hours (newest first):\n{_format(headlines)}\n\n"
                "Classify the shock as ONE_OFF or ONGOING.")
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM,
            messages=[{"role": "user", "content": user}],
            output_format=NewsVerdict,
        )
        if resp.stop_reason == "refusal":
            log.warning("news classifier refused (request %s)", getattr(resp, "_request_id", "?"))
            return None
        return resp.parsed_output

    def classify(self, headlines: list[dict], vix_context: dict) -> dict:
        answers = []
        for i in range(self.votes):
            v, raw = None, None
            try:
                v = self.ask_once(headlines, vix_context)
                raw = v.model_dump() if v else {"error": "refusal"}
            except Exception as e:  # noqa: BLE001 — any failure is a "no" vote
                log.error("news vote %d failed: %s", i + 1, e)
                raw = {"error": str(e)[:300]}
            label = v.label if v else "ERROR"
            self.db.execute("INSERT INTO news_votes (ts, vote, label, confidence, reason, raw) VALUES (?,?,?,?,?,?)",
                            (utcnow(), i + 1, label, v.confidence if v else None, v.reason if v else None,
                             json.dumps(raw)))
            answers.append({"label": label, "confidence": v.confidence if v else None,
                            "reason": v.reason if v else raw.get("error")})
        all_one_off = len(answers) == self.votes and all(a["label"] == "ONE_OFF" for a in answers)
        any_ongoing = any(a["label"] == "ONGOING" for a in answers)
        return {"proceed": all_one_off, "ongoing": any_ongoing, "answers": answers}
