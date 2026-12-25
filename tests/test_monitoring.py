"""Local monitoring surface: the event log, the status snapshot, the lock and the alert."""

import json
import pathlib

import pytest

from engine.alerts import notify_stage_failure
from engine.brain.transport import TransportError
from engine.events import read_events, read_status, record_event, write_atomic, write_status
from engine.lock import RunLockedError, run_lock


def test_events_append_in_order(tmp_path: pathlib.Path) -> None:
    record_event(tmp_path, {"stage": "first", "status": "completed"})
    record_event(tmp_path, {"stage": "second", "status": "failed"})

    assert [event["stage"] for event in read_events(tmp_path)] == ["first", "second"]


def test_reading_an_absent_log_returns_nothing(tmp_path: pathlib.Path) -> None:
    assert read_events(tmp_path) == []
    assert read_status(tmp_path) is None


def test_the_status_snapshot_is_replaced_not_appended(tmp_path: pathlib.Path) -> None:
    write_status(tmp_path, {"state": "running"})
    write_status(tmp_path, {"state": "completed"})

    assert read_status(tmp_path) == {"state": "completed"}
    assert [path.name for path in tmp_path.iterdir()] == ["status.json"]


def test_an_atomic_write_leaves_no_temporary_file(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "nested" / "document.json"

    write_atomic(target, json.dumps({"ok": True}))

    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert [path.name for path in target.parent.iterdir()] == ["document.json"]


def test_a_held_lock_refuses_a_second_writer(tmp_path: pathlib.Path) -> None:
    with run_lock(tmp_path):
        with pytest.raises(RunLockedError, match="already being written"):
            with run_lock(tmp_path):
                pass

    with run_lock(tmp_path):
        pass


def test_an_alert_stays_quiet_without_a_bot(tmp_path: pathlib.Path, stub_transport) -> None:
    stub = stub_transport([])

    sent = notify_stage_failure(
        run_id="run-1", account="account_01", stage="04_voice", error="boom", environ={}, transport=stub
    )

    assert sent is False
    assert stub.calls == []


def test_an_alert_names_the_run_stage_and_error(stub_transport) -> None:
    stub = stub_transport([{"ok": True}])

    sent = notify_stage_failure(
        run_id="run-1",
        account="account_01",
        stage="04_voice",
        error="Gemini TTS 429",
        environ={"TELEGRAM_BOT_TOKEN": "bot-token", "TELEGRAM_CHAT_ID": "42"},
        transport=stub,
    )

    assert sent is True
    call = stub.calls[0]
    assert call["url"] == "https://api.telegram.org/botbot-token/sendMessage"
    assert call["payload"]["chat_id"] == "42"
    assert "04_voice" in call["payload"]["text"]
    assert "429" in call["payload"]["text"]


def test_a_failing_alert_never_raises(stub_transport) -> None:
    stub = stub_transport([TransportError("500 telegram is down")])

    sent = notify_stage_failure(
        run_id="run-1",
        account="account_01",
        stage="04_voice",
        error="boom",
        environ={"TELEGRAM_BOT_TOKEN": "bot-token", "TELEGRAM_CHAT_ID": "42"},
        transport=stub,
    )

    assert sent is False
