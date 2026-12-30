"""The Google chain plus its Cloudflare last resort: order, stop rules and backoff."""

from __future__ import annotations

import json

import pytest

from engine.brain.gemini import (
    CLOUDFLARE_MODEL,
    FLASH_MODEL,
    LITE_FLASH_MODEL,
    MODEL_CHAIN,
    GeminiClient,
    GeminiWriterError,
)
from engine.brain.transport import TransportError
from engine.brain.writing import ScriptWriter, WritingFailed
from engine.contracts import AccountId

PSYCH = "account_01_psychology"
CF_ENV = {
    "GEMINI_API_KEY": "env-only-key",
    "CLOUDFLARE_ACCOUNT_ID": "acct",
    "CLOUDFLARE_API_TOKEN": "cf-token",
}


def _script() -> dict:
    from engine.brain.stub import StubScriptClient

    return StubScriptClient(account=PSYCH).script()


def _gemini_reply(payload: dict | None = None, text: str | None = None) -> dict:
    body = text if text is not None else json.dumps(payload or _script())
    return {"candidates": [{"content": {"parts": [{"text": body}]}}]}


def _cloudflare_reply(text: str | None = None) -> dict:
    body = text if text is not None else json.dumps(_script())
    return {"choices": [{"message": {"role": "assistant", "content": body}}]}


def _client(stub, environ=None, **kwargs) -> GeminiClient:
    return GeminiClient(
        transport=stub,
        environ=CF_ENV if environ is None else environ,
        sleep=kwargs.pop("sleep", lambda seconds: None),
        clock=kwargs.pop("clock", lambda: 0.0),
        **kwargs,
    )


def test_the_lite_flash_model_is_the_fifth_google_candidate(stub_transport) -> None:
    errors = [TransportError("HTTP 503", status=503) for _ in range(4)]
    stub = stub_transport([*errors, _gemini_reply()])

    reply = _client(stub).generate_json("write the script")

    assert MODEL_CHAIN[-1] == LITE_FLASH_MODEL
    assert reply.model == LITE_FLASH_MODEL
    assert reply.provider == "gemini"
    assert reply.attempts == 5
    assert stub.calls[-1]["url"].endswith(f"/{LITE_FLASH_MODEL}:generateContent")


def test_all_google_models_failing_retryably_fall_back_to_cloudflare(stub_transport) -> None:
    errors = [TransportError("HTTP 503", status=503) for _ in range(len(MODEL_CHAIN))]
    stub = stub_transport([*errors, _cloudflare_reply()])

    reply = _client(stub).generate_json("write the script")

    assert reply.model == CLOUDFLARE_MODEL
    assert reply.provider == "cloudflare"
    assert reply.attempts == len(MODEL_CHAIN) + 1
    assert "503" in reply.fallback_reason
    last = stub.calls[-1]
    assert last["url"].endswith("/ai/v1/chat/completions")
    assert last["headers"]["Authorization"] == "Bearer cf-token"
    assert last["payload"]["model"] == CLOUDFLARE_MODEL
    assert "write the script" in last["payload"]["messages"][0]["content"]


def test_cloudflare_is_not_used_when_its_credentials_are_missing(stub_transport) -> None:
    errors = [TransportError("HTTP 503", status=503) for _ in range(len(MODEL_CHAIN))]
    stub = stub_transport(errors)

    with pytest.raises(GeminiWriterError) as caught:
        _client(stub, environ={"GEMINI_API_KEY": "env-only-key"}).generate_json("write")

    assert all(model in str(caught.value) for model in MODEL_CHAIN)
    assert len(stub.calls) == len(MODEL_CHAIN)
    assert all("/ai/v1/chat/completions" not in call["url"] for call in stub.calls)


@pytest.mark.parametrize("status", [401, 403])
def test_a_bad_key_or_forbidden_stops_before_any_fallback(
    stub_transport, status: int
) -> None:
    stub = stub_transport([TransportError(f"HTTP {status}", status=status)])

    with pytest.raises(GeminiWriterError, match=str(status)):
        _client(stub).generate_json("write")

    assert len(stub.calls) == 1


def test_a_shape_miss_never_reaches_cloudflare(stub_transport) -> None:
    stub = stub_transport(
        [_gemini_reply(text="[]"), TransportError("HTTP 503", status=503)]
    )

    with pytest.raises(GeminiWriterError):
        _client(stub, models=("gemma-4-31b-it", "gemma-4-26b-a4b-it")).generate_json("write")

    assert len(stub.calls) == 2
    assert all("/ai/v1/chat/completions" not in call["url"] for call in stub.calls)


def test_retryable_errors_wait_two_then_four_seconds(stub_transport) -> None:
    slept: list[float] = []
    stub = stub_transport(
        [TransportError("HTTP 503", status=503), TransportError("HTTP 429", status=429),
         _gemini_reply()]
    )

    reply = _client(
        stub,
        sleep=lambda seconds: slept.append(seconds),
        backoff_seconds=0.0,
        models=("gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemini-3.8-flash"),
    ).generate_json("write")

    assert reply.model == "gemini-3.8-flash"
    assert slept == [2.0, 4.0]


def test_a_cloudflare_failure_is_named_and_redacted(stub_transport) -> None:
    errors = [TransportError("HTTP 503", status=503) for _ in range(len(MODEL_CHAIN))]
    leak = TransportError("HTTP 500 key=cf-token rejected", status=500)
    stub = stub_transport([*errors, leak])

    with pytest.raises(GeminiWriterError) as caught:
        _client(stub).generate_json("write")

    message = str(caught.value)
    assert CLOUDFLARE_MODEL in message
    assert "cf-token" not in message


def test_a_cloudflare_draft_still_faces_the_account_gates(stub_transport) -> None:
    leaky = _script() | {
        "hook": "once upon a time a boy found a key in the attic tonight"
    }
    errors = [TransportError("HTTP 503", status=503) for _ in range(len(MODEL_CHAIN))]
    stub = stub_transport([*errors, _cloudflare_reply(json.dumps(leaky))])

    with pytest.raises(WritingFailed, match="CROSS_ACCOUNT_TERM"):
        ScriptWriter(_client(stub), account=AccountId(PSYCH), repair_attempts=0).write(
            "Why some people go quiet in a conflict."
        )


def test_a_read_timeout_moves_to_the_next_model(stub_transport) -> None:
    stub = stub_transport([TransportError("The read operation timed out"), _gemini_reply()])

    reply = _client(stub).generate_json("write the script")

    assert reply.model == MODEL_CHAIN[1]
    assert reply.attempts == 2


def test_a_raw_timeout_error_is_retryable(stub_transport) -> None:
    stub = stub_transport([TimeoutError("timed out"), _gemini_reply()])

    reply = _client(stub).generate_json("write the script")

    assert reply.model == MODEL_CHAIN[1]
    assert reply.attempts == 2


def test_a_400_that_mentions_a_timeout_still_stops(stub_transport) -> None:
    stub = stub_transport([TransportError("HTTP 400: timeout is invalid", status=400)])

    with pytest.raises(GeminiWriterError):
        _client(stub).generate_json("write the script")

    assert len(stub.calls) == 1


def test_503_then_a_read_timeout_walks_the_chain_to_cloudflare(stub_transport) -> None:
    stub = stub_transport(
        [
            TransportError("HTTP 503 Service Unavailable", status=503),
            TransportError("HTTP 503 Service Unavailable", status=503),
            TransportError("The read operation timed out"),
            TransportError("HTTP 503 Service Unavailable", status=503),
            TransportError("HTTP 503 Service Unavailable", status=503),
            _cloudflare_reply(),
        ]
    )
    slept: list[float] = []

    reply = _client(stub, sleep=slept.append).generate_json("write the script")

    asked = [call["url"].split("/models/")[-1].split(":")[0] for call in stub.calls[:5]]
    assert asked == list(MODEL_CHAIN)
    assert stub.calls[2]["url"].endswith(f"/{FLASH_MODEL}:generateContent")
    assert "api.cloudflare.com" in stub.calls[5]["url"]
    assert reply.model == CLOUDFLARE_MODEL
    assert reply.provider == "cloudflare"
    assert reply.attempts == 6
    assert slept == [2.0, 4.0, 8.0, 8.0]
