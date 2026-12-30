"""Approval gate: scripted decisions, audit log, Telegram credentials from env only."""

import pathlib

import pytest
from pydantic import ValidationError

from engine.approvals import (
    APPROVALS_NAME,
    ApprovalError,
    ApprovalRequest,
    StubApprovalChannel,
    TelegramApprovalChannel,
    approval_text,
    github_run_url,
    latest_approval,
    load_approvals,
    parse_callback,
    reason_from_message,
    record_approval,
)
from engine.contracts import AccountId, ApprovalDecision, StageName


def _request(tmp_path: pathlib.Path) -> ApprovalRequest:
    video = tmp_path / "final.mp4"
    video.write_bytes(b"fake master")
    return ApprovalRequest(
        run_id="run-1234",
        account=AccountId.PSYCHOLOGY,
        summary="6s vertical master ready for approval",
        video_path=video,
    )


def test_stub_returns_an_approval_event(tmp_path: pathlib.Path) -> None:
    channel = StubApprovalChannel([(ApprovalDecision.APPROVED.value, None)])
    event = channel.request(_request(tmp_path), timeout=0)
    assert event.decision is ApprovalDecision.APPROVED
    assert event.stage is StageName.APPROVAL
    assert event.run_id == "run-1234"
    assert event.artifact_refs == [str(tmp_path / "final.mp4")]


def test_rejection_needs_a_written_reason(tmp_path: pathlib.Path) -> None:
    channel = StubApprovalChannel([(ApprovalDecision.REJECTED.value, "no")])
    with pytest.raises(ValidationError, match="written reason"):
        channel.request(_request(tmp_path), timeout=0)


def test_stub_refuses_when_it_runs_out_of_decisions(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ApprovalError, match="out of scripted"):
        StubApprovalChannel([]).request(_request(tmp_path), timeout=0)


def test_audit_log_roundtrip_and_latest_decision(tmp_path: pathlib.Path) -> None:
    channel = StubApprovalChannel(
        [
            (ApprovalDecision.REJECTED.value, "The cut repeated itself in the middle."),
            (ApprovalDecision.APPROVED.value, None),
        ]
    )
    record_approval(tmp_path, channel.request(_request(tmp_path), timeout=0))
    record_approval(tmp_path, channel.request(_request(tmp_path), timeout=0))

    events = load_approvals(tmp_path)
    assert [event.decision for event in events] == [
        ApprovalDecision.REJECTED,
        ApprovalDecision.APPROVED,
    ]
    assert events[0].note == "The cut repeated itself in the middle."
    assert latest_approval(tmp_path, "run-1234").decision is ApprovalDecision.APPROVED
    assert latest_approval(tmp_path, "another-run") is None
    assert (tmp_path / APPROVALS_NAME).read_text(encoding="utf-8").count("\n") == 2


def test_telegram_credentials_come_from_the_environment_only() -> None:
    with pytest.raises(ApprovalError, match="TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID"):
        TelegramApprovalChannel(environ={}).credentials()

    with pytest.raises(ApprovalError, match="numeric chat id"):
        TelegramApprovalChannel(
            environ={"TELEGRAM_BOT_TOKEN": "token", "TELEGRAM_CHAT_ID": "not-a-number"}
        ).credentials()

    channel = TelegramApprovalChannel(
        environ={"TELEGRAM_BOT_TOKEN": "token", "TELEGRAM_CHAT_ID": "42"}
    )
    assert channel.credentials() == ("token", 42)


def test_telegram_never_calls_out_without_credentials(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ApprovalError, match="TELEGRAM_BOT_TOKEN"):
        TelegramApprovalChannel(environ={}).request(_request(tmp_path), timeout=1)


def test_callback_and_reason_parsing() -> None:
    assert parse_callback("approve:run-1234") == ApprovalDecision.APPROVED.value
    assert parse_callback("reject:run-1234") == ApprovalDecision.REJECTED.value
    assert parse_callback("other:run-1234") is None
    assert parse_callback(None) is None
    assert reason_from_message("  too dark and fast  ") == "too dark and fast"
    assert reason_from_message("no") is None
    assert reason_from_message(None) is None


class _FakeMessage:
    message_id = 7


class _FakeCallback:
    def __init__(self, data: str) -> None:
        self.data = data
        self.message = _FakeMessage()
        self.answered = False

    async def answer(self) -> None:
        self.answered = True


class _FakeUpdate:
    def __init__(self, callback: _FakeCallback) -> None:
        self.update_id = 1
        self.callback_query = callback

    @property
    def effective_message(self) -> None:
        return None


class _FakeBot:
    """A bot that records text and refuses to upload a video."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.messages: list[str] = []
        self.video_calls = 0
        self._updates = [_FakeUpdate(_FakeCallback("approve:run-1234"))]

    async def send_message(
        self,
        chat_id: int,
        text: str,
        reply_markup=None,
        disable_web_page_preview: bool | None = None,
    ) -> _FakeMessage:
        self.messages.append(text)
        return _FakeMessage()

    async def send_video(self, *args, **kwargs) -> None:
        self.video_calls += 1
        raise AssertionError("the approval gate must never upload the video")

    async def get_updates(self, offset=None, timeout=None):
        updates, self._updates = self._updates, []
        return updates


def test_a_github_run_url_is_built_only_when_the_job_names_it() -> None:
    assert github_run_url({}) is None
    assert github_run_url({"GITHUB_REPOSITORY": "owner/repo"}) is None
    assert github_run_url({"GITHUB_RUN_ID": "9"}) is None
    assert (
        github_run_url(
            {
                "GITHUB_SERVER_URL": "https://github.com",
                "GITHUB_REPOSITORY": "owner/repo",
                "GITHUB_RUN_ID": "12345",
            }
        )
        == "https://github.com/owner/repo/actions/runs/12345"
    )


def test_approval_text_carries_duration_size_quality_and_the_run_link(
    tmp_path: pathlib.Path,
) -> None:
    request = ApprovalRequest(
        run_id="run-1234",
        account=AccountId.PSYCHOLOGY,
        summary="account_01_psychology: 120s vertical master ready for approval",
        video_path=tmp_path / "final.mp4",
        duration_seconds=120.0,
        size_bytes=60 * 1024 * 1024,
        quality={"ok": True, "checks": 9},
    )

    text = approval_text(
        request,
        {
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_RUN_ID": "12345",
        },
    )

    assert "account_01_psychology" in text
    assert "120.0s" in text and "60.0 MB" in text
    assert "Quality: passed (9 checks)" in text
    assert "https://github.com/owner/repo/actions/runs/12345" in text


def test_telegram_approval_is_text_only_and_survives_a_file_over_50mb(
    tmp_path: pathlib.Path,
) -> None:
    video = tmp_path / "final.mp4"
    video.write_bytes(b"a" * 16)  # the size in the request is what matters, not an upload
    request = ApprovalRequest(
        run_id="run-1234",
        account=AccountId.PSYCHOLOGY,
        summary="120s vertical master ready for approval",
        video_path=video,
        duration_seconds=120.0,
        size_bytes=60 * 1024 * 1024,
        quality={"ok": True, "checks": 9},
    )
    bot = _FakeBot("token")
    channel = TelegramApprovalChannel(
        environ={
            "TELEGRAM_BOT_TOKEN": "token",
            "TELEGRAM_CHAT_ID": "42",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_RUN_ID": "12345",
        },
        poll_interval=0.0,
        bot_factory=lambda token: bot,
    )

    event = channel.request(request, timeout=1.0)

    assert event.decision is ApprovalDecision.APPROVED
    assert bot.video_calls == 0
    assert bot.messages and "owner/repo/actions/runs/12345" in bot.messages[0]
    assert "60.0 MB" in bot.messages[0]
