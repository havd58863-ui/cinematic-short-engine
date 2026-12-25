"""Human approval gate: Telegram in production, scripted offline, always audited.

Every decision is written to `approvals.jsonl` in the run directory as an
`ApprovalEvent`, so a rejection with its written reason survives the run, a
resumed run does not ask twice for an approval it already has, and a later
approval can supersede an earlier rejection with both events kept.
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Protocol

from pydantic import Field

from engine.contracts import AccountId, ApprovalDecision, ApprovalEvent, StageName, StrictModel

APPROVALS_NAME = "approvals.jsonl"
TELEGRAM_TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ENV = "TELEGRAM_CHAT_ID"
APPROVE_LABEL = "approve"
REJECT_LABEL = "reject"


class ApprovalError(RuntimeError):
    """The approval gate cannot run as configured, or no usable answer arrived."""


class ApprovalRequest(StrictModel):
    run_id: str = Field(min_length=4, max_length=120)
    account: AccountId
    summary: str = Field(min_length=1, max_length=2000)
    video_path: pathlib.Path
    quality: dict[str, float | int | str | bool] = Field(default_factory=dict)


class ApprovalChannel(Protocol):
    name: str

    def request(self, request: ApprovalRequest, *, timeout: float) -> ApprovalEvent: ...


def record_approval(run_dir: str | pathlib.Path, event: ApprovalEvent) -> pathlib.Path:
    path = pathlib.Path(run_dir) / APPROVALS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(event.model_dump_json() + "\n")
    return path


def load_approvals(run_dir: str | pathlib.Path) -> list[ApprovalEvent]:
    path = pathlib.Path(run_dir) / APPROVALS_NAME
    if not path.is_file():
        return []
    return [
        ApprovalEvent.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def latest_approval(run_dir: str | pathlib.Path, run_id: str) -> ApprovalEvent | None:
    events = [event for event in load_approvals(run_dir) if event.run_id == run_id]
    return events[-1] if events else None


class StubApprovalChannel:
    """Scripted decisions consumed in order; tests never touch Telegram."""

    name = "stub"

    def __init__(
        self,
        decisions: Sequence[tuple[str, str | None]] | None = None,
        *,
        approver: str = "local-stub",
    ) -> None:
        scripted = [(ApprovalDecision.APPROVED.value, None)] if decisions is None else list(decisions)
        self._decisions = scripted
        self._approver = approver
        self.calls: list[ApprovalRequest] = []

    def request(self, request: ApprovalRequest, *, timeout: float = 0.0) -> ApprovalEvent:
        self.calls.append(request)
        if not self._decisions:
            raise ApprovalError("StubApprovalChannel ran out of scripted decisions")
        decision, note = self._decisions.pop(0)
        return ApprovalEvent(
            run_id=request.run_id,
            stage=StageName.APPROVAL,
            approver=self._approver,
            decision=ApprovalDecision(decision),
            decided_at=datetime.now(UTC),
            note=note,
            artifact_refs=[str(request.video_path)],
            account=request.account,
        )


def parse_callback(data: str | None) -> str | None:
    """Map a button payload to a decision, ignoring anything else."""
    if not data:
        return None
    label, _, _run_id = data.partition(":")
    if label == APPROVE_LABEL:
        return ApprovalDecision.APPROVED.value
    if label == REJECT_LABEL:
        return ApprovalDecision.REJECTED.value
    return None


def reason_from_message(text: str | None) -> str | None:
    words = (text or "").split()
    return " ".join(words) if len(words) >= 3 else None


class TelegramApprovalChannel:
    """python-telegram-bot channel; token and chat id come from the environment only."""

    name = "telegram"

    def __init__(
        self,
        *,
        environ: Mapping[str, str] | None = None,
        poll_interval: float = 2.0,
        default_timeout: float = 900.0,
    ) -> None:
        self._env = os.environ if environ is None else environ
        self._poll_interval = poll_interval
        self._default_timeout = default_timeout

    def credentials(self) -> tuple[str, int]:
        token = self._env.get(TELEGRAM_TOKEN_ENV)
        chat_id = self._env.get(TELEGRAM_CHAT_ENV)
        missing = [
            name
            for name, value in ((TELEGRAM_TOKEN_ENV, token), (TELEGRAM_CHAT_ENV, chat_id))
            if not value
        ]
        if missing:
            raise ApprovalError(
                f"Telegram approval needs {', '.join(missing)} in the environment "
                "(secrets never live in code or config)"
            )
        try:
            return str(token), int(str(chat_id))
        except ValueError as exc:
            raise ApprovalError(f"{TELEGRAM_CHAT_ENV} must be a numeric chat id") from exc

    def request(self, request: ApprovalRequest, *, timeout: float | None = None) -> ApprovalEvent:
        token, chat_id = self.credentials()
        return asyncio.run(self._ask(token, chat_id, request, timeout or self._default_timeout))

    async def _ask(
        self, token: str, chat_id: int, request: ApprovalRequest, timeout: float
    ) -> ApprovalEvent:
        try:
            from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup
        except ImportError as exc:  # pragma: no cover - the dependency ships in the core lock
            raise ApprovalError("python-telegram-bot is not installed") from exc

        bot = Bot(token)
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "Approve", callback_data=f"{APPROVE_LABEL}:{request.run_id}"
                    ),
                    InlineKeyboardButton(
                        "Reject", callback_data=f"{REJECT_LABEL}:{request.run_id}"
                    ),
                ]
            ]
        )
        prompt = await bot.send_video(
            chat_id=chat_id,
            video=str(request.video_path),
            caption=request.summary,
            reply_markup=keyboard,
        )
        deadline = time.monotonic() + timeout
        offset: int | None = None
        decision: str | None = None
        while decision is None and time.monotonic() < deadline:
            updates = await bot.get_updates(offset=offset, timeout=self._poll_interval)
            for update in updates:
                offset = update.update_id + 1
                callback = update.callback_query
                if callback is None or callback.message is None:
                    continue
                if callback.message.message_id != prompt.message_id:
                    continue
                decision = parse_callback(callback.data)
                if decision is not None:
                    await callback.answer()
                    break
        if decision is None:
            raise ApprovalError(f"No Telegram answer within {timeout:.0f}s")

        note: str | None = None
        if decision == ApprovalDecision.REJECTED.value:
            await bot.send_message(
                chat_id=chat_id, text="Reply with the reason for the rejection (at least 3 words)."
            )
            while note is None and time.monotonic() < deadline:
                updates = await bot.get_updates(offset=offset, timeout=self._poll_interval)
                for update in updates:
                    offset = update.update_id + 1
                    message = update.effective_message
                    note = reason_from_message(message.text if message is not None else None)
                    if note is not None:
                        break
            if note is None:
                raise ApprovalError("The rejection arrived without a written reason")

        return ApprovalEvent(
            run_id=request.run_id,
            stage=StageName.APPROVAL,
            approver=f"telegram:{chat_id}",
            decision=ApprovalDecision(decision),
            decided_at=datetime.now(UTC),
            note=note,
            artifact_refs=[str(request.video_path)],
            account=request.account,
        )
