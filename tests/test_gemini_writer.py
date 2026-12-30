"""The Gemini writer: model order, quota fallback, key handling and call spacing."""

from __future__ import annotations

import json
import pathlib

import pytest

from engine.brain.gemini import (
    FALLBACK_MODEL,
    FLASH_MODEL,
    MODEL_CHAIN,
    PRIMARY_MODEL,
    GeminiClient,
    GeminiWriterError,
)
from engine.brain.transport import TransportError
from engine.brain.writing import ScriptWriter
from engine.contracts import AccountId
from engine.orchestrator import PipelineRequest, run_pipeline

PSYCH = AccountId.PSYCHOLOGY


def _reply(payload: dict | None = None, text: str | None = None) -> dict:
    body = text if text is not None else json.dumps(payload or _script())
    return {"candidates": [{"content": {"parts": [{"text": body}]}}]}


def _script() -> dict:
    from engine.brain.stub import StubScriptClient

    return StubScriptClient(account=PSYCH).script()


def _client(stub, environ=None, **kwargs) -> GeminiClient:
    return GeminiClient(
        transport=stub,
        environ={"GEMINI_API_KEY": "env-only-key"} if environ is None else environ,
        sleep=kwargs.pop("sleep", lambda seconds: None),
        clock=kwargs.pop("clock", lambda: 0.0),
        **kwargs,
    )


def test_the_primary_model_answers_and_the_key_stays_in_a_header(stub_transport) -> None:
    stub = stub_transport([_reply()])
    client = _client(stub)

    reply = client.generate_json("write the script")

    assert reply.model == PRIMARY_MODEL
    assert reply.attempts == 1
    assert reply.fallback_reason is None
    assert reply.payload == _script()
    assert stub.calls[0]["url"].endswith(f"/{PRIMARY_MODEL}:generateContent")
    assert "key=" not in stub.calls[0]["url"]
    assert stub.calls[0]["headers"]["x-goog-api-key"] == "env-only-key"
    assert stub.calls[0]["payload"]["generationConfig"]["responseMimeType"] == "application/json"
    assert client.telemetry == {
        "answered_model": PRIMARY_MODEL,
        "provider": "gemini",
        "api_attempts": 1,
        "fallback_reason": None,
    }


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_quota_or_server_error_falls_back_to_the_smaller_model(
    stub_transport, status: int
) -> None:
    stub = stub_transport([TransportError(f"HTTP {status}", status=status), _reply()])
    client = _client(stub)

    reply = client.generate_json("write the script")

    assert reply.model == FALLBACK_MODEL
    assert reply.attempts == 2
    assert str(status) in reply.fallback_reason
    assert [call["url"].rsplit("/", 1)[-1].split(":")[0] for call in stub.calls] == [
        PRIMARY_MODEL,
        FALLBACK_MODEL,
    ]
    assert client.telemetry["answered_model"] == FALLBACK_MODEL
    assert client.telemetry["api_attempts"] == 2


@pytest.mark.parametrize("status", [400, 403])
def test_a_bad_request_or_bad_key_stops_at_the_first_model(stub_transport, status: int) -> None:
    stub = stub_transport([TransportError(f"HTTP {status}", status=status)])
    client = _client(stub)

    with pytest.raises(GeminiWriterError, match=str(status)):
        client.generate_json("write the script")

    assert len(stub.calls) == 1
    assert client.telemetry == {}


def test_an_exhausted_chain_names_every_model(stub_transport) -> None:
    stub = stub_transport(
        [TransportError(f"HTTP {status}", status=status) for status in (429, 503, 500, 503, 503)]
    )

    with pytest.raises(GeminiWriterError) as caught:
        _client(stub).generate_json("write the script")

    message = str(caught.value)
    assert all(model in message for model in MODEL_CHAIN)
    assert "429" in message and "503" in message


def test_a_missing_key_stops_before_any_request(stub_transport) -> None:
    stub = stub_transport([])

    with pytest.raises(GeminiWriterError, match="GEMINI_API_KEY"):
        _client(stub, environ={}).generate_json("write the script")

    assert stub.calls == []


def test_the_google_key_is_accepted_as_the_fallback_name(stub_transport) -> None:
    stub = stub_transport([_reply()])

    reply = _client(stub, environ={"GOOGLE_API_KEY": "google-key"}).generate_json("write")

    assert reply.model == PRIMARY_MODEL
    assert stub.calls[0]["headers"]["x-goog-api-key"] == "google-key"


def test_a_blank_key_is_not_a_key(stub_transport) -> None:
    with pytest.raises(GeminiWriterError, match="GEMINI_API_KEY"):
        _client(stub_transport([]), environ={"GEMINI_API_KEY": "   "}).generate_json("write")


def test_an_empty_prompt_never_reaches_the_api(stub_transport) -> None:
    stub = stub_transport([])

    with pytest.raises(GeminiWriterError, match="empty prompt"):
        _client(stub).generate_json("  ")

    assert stub.calls == []


@pytest.mark.parametrize("body", ["not json", "[1, 2]", "[]"])
def test_a_reply_outside_json_is_refused_by_the_last_model(
    stub_transport, body: str
) -> None:
    with pytest.raises(GeminiWriterError, match="JSON"):
        _client(stub_transport([_reply(text=body)]), models=(PRIMARY_MODEL,)).generate_json(
            "write"
        )


def test_a_reply_without_text_is_refused_by_the_last_model(stub_transport) -> None:
    with pytest.raises(GeminiWriterError, match="no text"):
        _client(stub_transport([{"candidates": []}]), models=(PRIMARY_MODEL,)).generate_json(
            "write"
        )


def test_a_single_element_array_is_unwrapped_before_the_contract(stub_transport) -> None:
    array = _reply(text=json.dumps([_script()]))
    stub = stub_transport([array])

    reply = _client(stub).generate_json("write")

    assert reply.payload == _script()
    assert reply.model == PRIMARY_MODEL
    assert reply.attempts == 1
    assert reply.fallback_reason is None
    prompt = stub.calls[0]["payload"]["contents"][0]["parts"][0]["text"]
    assert "Return a single JSON object" in prompt and "never a JSON array" in prompt


def test_the_unwrapped_array_still_passes_the_script_contract(stub_transport) -> None:
    draft = ScriptWriter(
        _client(stub_transport([_reply(text=json.dumps([_script()]))])), account=PSYCH
    ).write("Why waiting for certainty quietly becomes the decision.")

    assert draft.script == _script()
    assert draft.attempts == 1


@pytest.mark.parametrize(
    ("body", "reason"),
    [("[]", "an empty list"), ('[{"hook": "a"}, {"hook": "b"}]', "a list of 2 items")],
)
def test_an_unusable_array_on_the_smaller_model_moves_to_flash(
    stub_transport, body: str, reason: str
) -> None:
    stub = stub_transport([_reply(text=body), _reply()])

    reply = _client(stub, models=(FALLBACK_MODEL, FLASH_MODEL)).generate_json("write")

    assert reply.model == FLASH_MODEL
    assert reply.attempts == 2
    assert reply.payload == _script()
    assert reply.fallback_reason is not None
    assert FALLBACK_MODEL in reply.fallback_reason and reason in reply.fallback_reason
    assert [call["url"].split("/models/")[1].split(":")[0] for call in stub.calls] == [
        FALLBACK_MODEL,
        FLASH_MODEL,
    ]


def test_a_plain_text_reply_moves_to_the_next_model(stub_transport) -> None:
    stub = stub_transport([_reply(text="I would rather describe the script."), _reply()])

    reply = _client(stub, models=(FALLBACK_MODEL, FLASH_MODEL)).generate_json("write")

    assert reply.model == FLASH_MODEL
    assert reply.fallback_reason is not None and "did not return JSON" in reply.fallback_reason


def test_a_bad_reply_does_not_swallow_a_403_on_the_next_model(stub_transport) -> None:
    stub = stub_transport([_reply(text="[]"), TransportError("HTTP 403", status=403)])

    with pytest.raises(GeminiWriterError) as caught:
        _client(stub, models=(FALLBACK_MODEL, FLASH_MODEL)).generate_json("write")

    message = str(caught.value)
    assert "an empty list" in message and "403" in message
    assert len(stub.calls) == 2


def test_a_repair_waits_out_the_free_tier_window(stub_transport) -> None:
    slept: list[float] = []
    now = {"seconds": 0.0}

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now["seconds"] += seconds

    stub = stub_transport([_reply(), _reply()])
    client = _client(stub, sleep=sleep, clock=lambda: now["seconds"], backoff_seconds=12.0)

    client.generate_json("first draft")
    client.generate_json("repair")

    assert slept == [12.0]
    assert len(stub.calls) == 2


def test_a_slow_caller_does_not_wait_twice(stub_transport) -> None:
    slept: list[float] = []
    now = {"seconds": 0.0}

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now["seconds"] += seconds

    client = _client(
        stub_transport([_reply(), _reply()]),
        sleep=sleep,
        clock=lambda: now["seconds"],
        backoff_seconds=12.0,
    )

    client.generate_json("first draft")
    now["seconds"] += 30.0
    client.generate_json("repair")

    assert slept == []


def test_the_script_writer_accepts_the_gemini_reply(stub_transport) -> None:
    draft = ScriptWriter(_client(stub_transport([_reply()])), account=PSYCH).write(
        "Why waiting for certainty quietly becomes the decision."
    )

    assert draft.attempts == 1
    assert draft.script == _script()


def test_a_bad_gemini_draft_is_repaired_not_accepted(stub_transport) -> None:
    broken = _script() | {"hook": "too short."}

    draft = ScriptWriter(
        _client(stub_transport([_reply(broken), _reply()])), account=PSYCH, repair_attempts=1
    ).write("Why waiting for certainty quietly becomes the decision.")

    assert draft.attempts == 2


def _request(tmp_path: pathlib.Path, **overrides) -> PipelineRequest:
    values = {
        "account": PSYCH,
        "output_dir": tmp_path / "run",
        "run_id": "gemini-test",
        "duration_seconds": 5.0,
        "preset": "ultrafast",
    }
    values.update(overrides)
    return PipelineRequest(**values)


def test_the_stage_records_which_model_answered(
    stub_transport, tmp_path: pathlib.Path, monkeypatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-only-key")
    stub = stub_transport([TransportError("HTTP 429", status=429), _reply()])
    client = _client(stub)

    result = run_pipeline(_request(tmp_path, script_mode="gemini"), script_client=client)

    assert result["ok"] is True, result.get("error")
    metrics = json.loads((tmp_path / "run" / "run_manifest.json").read_text())["stages"][
        "04_script"
    ]["metrics"]
    assert metrics["script_mode"] == "gemini"
    assert metrics["writer"] == PRIMARY_MODEL
    assert metrics["answered_model"] == FALLBACK_MODEL
    assert metrics["provider"] == "gemini"
    assert metrics["api_attempts"] == 2
    assert "429" in metrics["fallback_reason"]


def test_a_writer_without_telemetry_records_only_the_mode(
    tmp_path: pathlib.Path,
) -> None:
    result = run_pipeline(_request(tmp_path, script_mode="stub"))

    assert result["ok"] is True, result.get("error")
    metrics = json.loads((tmp_path / "run" / "run_manifest.json").read_text())["stages"][
        "04_script"
    ]["metrics"]
    assert metrics["script_mode"] == "stub"
    assert metrics["writer"] == "stub"
    assert "answered_model" not in metrics


def test_a_missing_key_fails_the_stage_with_a_clear_message(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    result = run_pipeline(_request(tmp_path, script_mode="gemini"), script_client=GeminiClient())

    assert result["ok"] is False
    assert "GEMINI_API_KEY" in result["error"]
    assert "no request was sent" in result["error"]


def test_the_request_asks_for_minimal_thinking(stub_transport) -> None:
    stub = stub_transport([_reply()])

    _client(stub).generate_json("write the script")

    config = stub.calls[0]["payload"]["generationConfig"]
    assert config["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert "thinkingBudget" not in config
    assert "includeThoughts" not in config


def test_a_thought_part_is_skipped_and_the_answer_after_it_is_read(stub_transport) -> None:
    thinking = "* Account: psychology\n* Brief: why certainty is a trap"
    reply = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": thinking, "thought": True},
                        {"text": json.dumps(_script())},
                    ]
                }
            }
        ]
    }

    result = _client(stub_transport([reply])).generate_json("write the script")

    assert result.payload == _script()
    assert thinking not in json.dumps(result.payload)


def test_a_markdown_fence_around_the_json_is_removed(stub_transport) -> None:
    fenced = _reply(text="```json\n" + json.dumps(_script()) + "\n```")

    result = _client(stub_transport([fenced])).generate_json("write the script")

    assert result.payload == _script()


def test_a_fence_without_a_language_tag_is_removed(stub_transport) -> None:
    fenced = _reply(text="```\n" + json.dumps(_script()) + "\n```")

    assert _client(stub_transport([fenced])).generate_json("write").payload == _script()


def test_a_fenced_answer_behind_a_thought_part_is_read(stub_transport) -> None:
    reply = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "planning the beats", "thought": True},
                        {"text": "```json\n" + json.dumps(_script()) + "\n```"},
                    ]
                }
            }
        ]
    }

    assert _client(stub_transport([reply])).generate_json("write").payload == _script()


def test_a_thought_only_reply_is_refused_by_the_last_model(stub_transport) -> None:
    reply = {"candidates": [{"content": {"parts": [{"text": "still thinking", "thought": True}]}}]}

    with pytest.raises(GeminiWriterError, match="no text"):
        _client(stub_transport([reply]), models=(PRIMARY_MODEL,)).generate_json("write")
