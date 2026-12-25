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
