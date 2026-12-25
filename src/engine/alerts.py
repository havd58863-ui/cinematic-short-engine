"""Best-effort owner alerts on the Telegram bot the approval gate already uses.

An alert is an announcement, never a gate: it never raises, never blocks a run,
and stays silent offline so local runs keep working without a bot.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from engine.brain.transport import Transport, TransportError, UrllibTransport

TELEGRAM_TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ENV = "TELEGRAM_CHAT_ID"
TELEGRAM_API = "https://api.telegram.org"


def _message(run_id: str, account: str, stage: str, error: str) -> str:
    return (
        f"run {run_id} ({account}) failed at {stage}\n{error}\n"
        "Open the run directory for events.jsonl and the manifest."
    )


def notify_stage_failure(
    *,
    run_id: str,
    account: str,
    stage: str,
    error: str,
    environ: Mapping[str, str] | None = None,
    transport: Transport | None = None,
    timeout: float = 15.0,
) -> bool:
    """Send one message; return whether it went out. Never raises."""
    env = os.environ if environ is None else environ
    token = str(env.get(TELEGRAM_TOKEN_ENV) or "").strip()
    chat_id = str(env.get(TELEGRAM_CHAT_ENV) or "").strip()
    if not token or not chat_id:
        return False
    sender = transport or UrllibTransport()
    try:
        sender.post_json(
            f"{TELEGRAM_API}/bot{token}/sendMessage",
            {"chat_id": chat_id, "text": _message(run_id, account, stage, error)[:3900]},
            timeout=timeout,
        )
    except (TransportError, OSError, ValueError):
        return False
    return True
