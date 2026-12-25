"""Live-run preflight: every key a paid run needs is checked before any spend.

The pipeline refuses to start a live run with a missing key, because the
alternative is paying for the voice stage and three shots and then failing at
the approval gate. Keys are reported by name only; a value never leaves the
environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

LIVE_SECRETS = (
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_TOKEN",
    "GEMINI_API_KEY",
    "REACTOR_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)

REFERENCE_SECRETS = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")


class PreflightError(RuntimeError):
    """The live run cannot start as configured."""


def required_secrets(*, references: bool = True) -> tuple[str, ...]:
    """The Cloudflare pair is only required when the run asks for reference images."""
    if references:
        return LIVE_SECRETS
    return tuple(name for name in LIVE_SECRETS if name not in REFERENCE_SECRETS)


def check_live_secrets(
    environ: Mapping[str, str] | None = None,
    *,
    references: bool = True,
) -> dict[str, str]:
    """Return the resolved keys, or raise with every problem named at once."""
    env = os.environ if environ is None else environ
    names = required_secrets(references=references)
    missing = [name for name in names if not str(env.get(name) or "").strip()]
    problems = [f"missing {name}" for name in missing]
    chat_id = env.get("TELEGRAM_CHAT_ID") if "TELEGRAM_CHAT_ID" in names else None
    if chat_id is not None and str(chat_id).strip() and not str(chat_id).strip().lstrip("-").isdigit():
        problems.append("TELEGRAM_CHAT_ID must be a numeric chat id")
    if problems:
        raise PreflightError(
            "a live run needs every key up front, before any credit is spent: "
            + "; ".join(problems)
        )
    return {name: str(env[name]) for name in names}
