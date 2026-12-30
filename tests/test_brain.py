"""Offline tests for the Ollama client and the bounded write/repair loop."""

import io
import json
import urllib.error

import pytest

from engine.brain import transport as transport_module
from engine.brain.ollama import OllamaClient, OllamaError
from engine.brain.reply import ScriptReply
from engine.brain.transport import TransportError, UrllibTransport, redact_secrets
from engine.brain.writing import (
    ScriptWriter,
    WritingFailed,
    build_writing_prompt,
    script_text,
)
from engine.contracts import AccountId, StageStatus
from engine.orchestrator.pipeline import PipelineContext, PipelineRequest, _stage_script
from engine.validation import load_script_constraints

PSYCH = AccountId.PSYCHOLOGY
STORY = AccountId.STORYTELLING
CONSTRAINTS = load_script_constraints(PSYCH)


def filler(tag: str, count: int) -> str:
    return " ".join(f"{tag}{i}" for i in range(count)) + "."


def valid_psych() -> dict:
    return {
        "account": PSYCH.value,
        "title": "The Weight of Quiet",
        "hook_family": "recognition",
        "visual_metaphor": "A phone glowing face-up in an empty room.",
        "hook": filler("h", 10),
        "curiosity": filler("c", 40),
        "psychological_mechanism": filler("m", 70),
        "realization": filler("r", 55),
        "final_line": filler("f", 15),
    }


def story_script(
    *,
    cold_open: int = 12,
    question: int = 12,
    journey: int = 55,
    discovery: int = 30,
    emotional_turn: int = 25,
    payoff: int = 23,
    after_image: int = 12,
) -> dict:
    return {
        "account": STORY.value,
        "title": "The Lamp That Waited",
        "world": "A northern town under low grey light.",
        "hero_shot": "A lone figure at a rain-bright window.",
        "cold_open": filler("co", cold_open),
        "question": filler("qu", question),
        "journey": filler("jo", journey),
        "discovery": filler("di", discovery),
        "emotional_turn": filler("et", emotional_turn),
        "payoff": filler("pa", payoff),
        "after_image": filler("ai", after_image),
    }


def with_term(term: str, count: int) -> str:
    tokens = term.split() + [f"z{i}" for i in range(count - len(term.split()))]
    return " ".join(tokens) + "."


def reply(script: dict, **extra) -> dict:
    return {"model": "gemma4:12b", "response": json.dumps(script), **extra}


def test_client_uses_the_pinned_writer_and_the_config_budget(stub_transport) -> None:
    stub = stub_transport([reply(valid_psych())])
    client = OllamaClient(transport=stub, environ={})

    result = client.generate_json("write something")

    assert result.attempts == 1
    assert client.model.startswith("gemma4:12b@sha256:")
    assert stub.calls[0]["url"] == "http://127.0.0.1:11434/api/generate"
    payload = stub.calls[0]["payload"]
    assert payload["model"] == "gemma4:12b"
    assert payload["format"] == "json"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == pytest.approx(0.35)
    assert stub.calls[0]["timeout"] == 60.0


def test_client_reads_the_base_url_from_the_environment(stub_transport) -> None:
    stub = stub_transport([reply(valid_psych())])
    client = OllamaClient(
        transport=stub, environ={"OLLAMA_BASE_URL": "http://gpu-box:11434/"}, timeout=12.5
    )

    client.generate_json("write something")

    assert stub.calls[0]["url"] == "http://gpu-box:11434/api/generate"
    assert stub.calls[0]["timeout"] == 12.5


def test_client_retries_a_transport_failure_and_reports_the_attempt(stub_transport) -> None:
    stub = stub_transport([TransportError("connection refused"), reply(valid_psych())])
    client = OllamaClient(transport=stub, environ={})

    result = client.generate_json("write something")

    assert result.attempts == 2
    assert len(stub.calls) == 2


def test_client_stops_after_the_configured_retry_budget(stub_transport) -> None:
    stub = stub_transport([TransportError("boom")] * 3)
    client = OllamaClient(transport=stub, environ={})

    assert client.attempts_allowed == 3
    with pytest.raises(OllamaError, match="after 3 attempts"):
        client.generate_json("write something")
    assert len(stub.calls) == 3


def test_client_refuses_a_digest_that_is_not_the_pinned_one(stub_transport) -> None:
    stub = stub_transport([reply(valid_psych(), digest="sha256:deadbeef")])
    client = OllamaClient(transport=stub, environ={})

    with pytest.raises(OllamaError, match="but models.yaml pins"):
        client.generate_json("write something")


def test_client_refuses_another_model_or_non_json_text(stub_transport) -> None:
    other = stub_transport([{"model": "qwen2.5:0.5b", "response": "{}"}])
    with pytest.raises(OllamaError, match="but models.yaml selects"):
        OllamaClient(transport=other, environ={}).generate_json("write something")

    prose = stub_transport([{"model": "gemma4:12b", "response": "here is your script"}])
    with pytest.raises(OllamaError, match="did not return JSON"):
        OllamaClient(transport=prose, environ={}).generate_json("write something")

    array = stub_transport([{"model": "gemma4:12b", "response": "[1, 2]"}])
    with pytest.raises(OllamaError, match="expected a JSON object"):
        OllamaClient(transport=array, environ={}).generate_json("write something")


def test_client_refuses_an_empty_prompt_without_calling_out(stub_transport) -> None:
    stub = stub_transport([])
    with pytest.raises(OllamaError, match="empty prompt"):
        OllamaClient(transport=stub, environ={}).generate_json("   ")
    assert stub.calls == []


def test_writer_returns_the_first_valid_draft(stub_transport) -> None:
    stub = stub_transport([reply(valid_psych())])
    writer = ScriptWriter(OllamaClient(transport=stub, environ={}), account=PSYCH)

    draft = writer.write("Why waiting feels safe")

    assert draft.attempts == 1
    assert draft.account is PSYCH
    assert draft.script["hook"] == filler("h", 10)


def test_writer_repairs_with_the_named_issues(stub_transport) -> None:
    broken = valid_psych()
    broken["psychological_mechanism"] = filler("m", 30)
    stub = stub_transport([reply(broken), reply(valid_psych())])
    writer = ScriptWriter(OllamaClient(transport=stub, environ={}), account=PSYCH)

    draft = writer.write("Why waiting feels safe")

    assert draft.attempts == 2
    repair_prompt = stub.calls[1]["payload"]["prompt"]
    assert "was rejected" in repair_prompt
    assert "BEAT_BELOW_MIN" in repair_prompt
    assert "psychological_mechanism" in repair_prompt


def test_writer_feeds_cross_account_terms_back(stub_transport) -> None:
    leaky = valid_psych()
    leaky["curiosity"] = with_term("once upon a time", 40)
    stub = stub_transport([reply(leaky), reply(valid_psych())])
    writer = ScriptWriter(OllamaClient(transport=stub, environ={}), account=PSYCH)

    draft = writer.write("Why waiting feels safe")

    assert draft.attempts == 2
    assert "CROSS_ACCOUNT_TERM once upon a time" in stub.calls[1]["payload"]["prompt"]


def test_writer_gives_up_after_the_budget_and_names_every_issue(stub_transport) -> None:
    broken = valid_psych()
    broken["hook"] = filler("h", 30)
    stub = stub_transport([reply(broken)] * 3)
    writer = ScriptWriter(
        OllamaClient(transport=stub, environ={}), account=PSYCH, repair_attempts=2
    )

    with pytest.raises(WritingFailed) as excinfo:
        writer.write("Why waiting feels safe")

    assert excinfo.value.attempts == 3
    assert any("HOOK_TOO_LONG" in issue for issue in excinfo.value.issues)
    assert len(stub.calls) == 3


def test_prompt_lists_budgets_and_previous_issues() -> None:
    prompt = build_writing_prompt(
        account=PSYCH,
        constraints=CONSTRAINTS,
        brief="Why waiting feels safe",
        issues=["HOOK_TOO_LONG hook: expected <= 12, actual 30"],
    )
    assert PSYCH.value in prompt
    assert "Required fields:" in prompt
    assert "psychological_mechanism" in prompt
    assert "HOOK_TOO_LONG" in prompt


def test_script_text_flattens_every_field() -> None:
    script = valid_psych()
    text = script_text(script)
    assert script["title"] in text
    assert filler("m", 70) in text


def test_the_transport_keeps_the_http_status_and_the_error_body(monkeypatch) -> None:
    body = b'{"success":false,"errors":[{"code":5006,"message":"daily quota exceeded"}]}'
    headers = {"Retry-After": "30"}

    def refuse(request, timeout):
        error = urllib.error.HTTPError(
            request.full_url, 429, "Too Many Requests", headers, io.BytesIO(body)
        )
        raise error

    monkeypatch.setattr(transport_module.urllib.request, "urlopen", refuse)

    with pytest.raises(TransportError) as caught:
        UrllibTransport().request_json("POST", "https://example.test/run", {"prompt": "x"}, timeout=5)

    assert caught.value.status == 429
    assert "daily quota exceeded" in str(caught.value)
    assert caught.value.body is not None and "daily quota exceeded" in caught.value.body
    assert caught.value.retry_after == 30.0


def test_a_retry_after_the_transport_cannot_read_is_left_to_the_caller(monkeypatch) -> None:
    def refuse(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            429,
            "Too Many Requests",
            {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
            io.BytesIO(b"{}"),
        )

    monkeypatch.setattr(transport_module.urllib.request, "urlopen", refuse)

    with pytest.raises(TransportError) as caught:
        UrllibTransport().request_json("POST", "https://example.test/run", {}, timeout=5)

    assert caught.value.retry_after is None
    assert caught.value.body == "{}"


def test_a_key_in_a_url_or_a_header_is_masked_before_it_reaches_a_message() -> None:
    text = (
        "POST https://api.test/generate?key=AIza-secret-value failed: HTTP 401; "
        "x-goog-api-key: AIza-secret-value; body echoed AIza-secret-value"
    )

    redacted = redact_secrets(text, "AIza-secret-value")

    assert "AIza-secret-value" not in redacted
    assert "key=***" in redacted
    assert redacted.count("***") == 3


def test_redaction_leaves_a_harmless_message_alone() -> None:
    text = "Gemini TTS request failed on gemini-3.8-flash-tts: HTTP 503 UNAVAILABLE"

    assert redact_secrets(text) == text


def test_a_transport_error_never_carries_the_key_from_its_url(monkeypatch) -> None:
    def refuse(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error": "bad key"}')
        )

    monkeypatch.setattr(transport_module.urllib.request, "urlopen", refuse)

    with pytest.raises(TransportError) as caught:
        UrllibTransport().request_json(
            "POST", "https://api.test/models/x:generateContent?key=AIza-secret-value", {}, timeout=5
        )

    assert "AIza-secret-value" not in str(caught.value)
    assert "key=***" in str(caught.value)
    assert caught.value.status == 401


def test_the_prepared_client_replays_the_script_file(tmp_path) -> None:
    from engine.brain.stub import PreparedScriptClient

    path = tmp_path / "script.json"
    path.write_text(json.dumps(valid_psych()), encoding="utf-8")

    client = PreparedScriptClient(path)
    reply = client.generate_json("ignored prompt")

    assert reply.model == "prepared"
    assert reply.attempts == 1
    assert reply.payload == valid_psych()
    assert client.calls == ["ignored prompt"]


def test_a_prepared_script_passes_the_same_gates(tmp_path) -> None:
    from engine.brain.stub import PreparedScriptClient

    broken = valid_psych() | {"hook": filler("h", 30)}
    path = tmp_path / "script.json"
    path.write_text(json.dumps(broken), encoding="utf-8")

    with pytest.raises(WritingFailed, match="HOOK_TOO_LONG"):
        ScriptWriter(PreparedScriptClient(path), account=PSYCH, repair_attempts=0).write(
            "Why waiting for certainty quietly becomes the decision."
        )


def test_a_219_word_story_is_written_first_time(stub_transport) -> None:
    script = story_script(
        question=13, journey=70, discovery=45, emotional_turn=35, payoff=32
    )
    stub = stub_transport([reply(script)])

    draft = ScriptWriter(OllamaClient(transport=stub, environ={}), account=STORY).write(
        "A library book returns every ten years."
    )

    assert draft.attempts == 1
    assert draft.length_warnings == []
    assert len(stub.calls) == 1


def test_a_story_over_the_soft_max_is_accepted_with_length_warnings(stub_transport) -> None:
    script = story_script(
        cold_open=18,
        question=18,
        journey=90,
        discovery=50,
        emotional_turn=40,
        payoff=40,
        after_image=14,
    )
    stub = stub_transport([reply(script)] * 3)
    writer = ScriptWriter(
        OllamaClient(transport=stub, environ={}), account=STORY, repair_attempts=2
    )

    draft = writer.write("A library book returns every ten years.")

    assert draft.attempts == 3
    assert draft.length_warnings
    assert any("WORDS_ABOVE_MAX" in warning for warning in draft.length_warnings)
    assert all("LENGTH_OUT_OF_SAFETY" not in warning for warning in draft.length_warnings)
    assert len(stub.calls) == 3


def test_a_story_beyond_the_hard_safety_range_is_never_accepted(stub_transport) -> None:
    script = story_script(
        cold_open=19,
        question=19,
        journey=100,
        discovery=60,
        emotional_turn=50,
        payoff=45,
        after_image=7,
    )
    stub = stub_transport([reply(script)] * 3)
    writer = ScriptWriter(
        OllamaClient(transport=stub, environ={}), account=STORY, repair_attempts=2
    )

    with pytest.raises(WritingFailed) as caught:
        writer.write("A library book returns every ten years.")

    assert any("LENGTH_OUT_OF_SAFETY" in issue for issue in caught.value.issues)


def test_a_story_below_the_hard_safety_floor_is_never_accepted(stub_transport) -> None:
    script = story_script(
        cold_open=10,
        question=8,
        journey=20,
        discovery=10,
        emotional_turn=8,
        payoff=7,
        after_image=7,
    )
    stub = stub_transport([reply(script)] * 3)
    writer = ScriptWriter(
        OllamaClient(transport=stub, environ={}), account=STORY, repair_attempts=2
    )

    with pytest.raises(WritingFailed) as caught:
        writer.write("A library book returns every ten years.")

    assert any("LENGTH_OUT_OF_SAFETY" in issue for issue in caught.value.issues)


def test_a_cross_account_leak_is_never_softened(stub_transport) -> None:
    script = story_script(
        cold_open=18,
        question=18,
        journey=90,
        discovery=50,
        emotional_turn=40,
        payoff=40,
        after_image=14,
    )
    script["journey"] = with_term("psychological mechanism", 90)
    stub = stub_transport([reply(script)] * 3)
    writer = ScriptWriter(
        OllamaClient(transport=stub, environ={}), account=STORY, repair_attempts=2
    )

    with pytest.raises(WritingFailed) as caught:
        writer.write("A library book returns every ten years.")

    assert any("CROSS_ACCOUNT_TERM" in issue for issue in caught.value.issues)


def test_the_script_stage_records_length_warnings(tmp_path) -> None:
    script = story_script(
        cold_open=18,
        question=18,
        journey=90,
        discovery=50,
        emotional_turn=40,
        payoff=40,
        after_image=14,
    )

    class FixedClient:
        model = "fixed"

        def generate_json(self, prompt: str) -> ScriptReply:
            return ScriptReply(model="fixed", payload=script, attempts=1)

    ctx = PipelineContext(
        request=PipelineRequest(
            account=STORY,
            output_dir=tmp_path,
            brief="A library book returns every ten years.",
        ),
        script_client=FixedClient(),
        voice=None,
        shots=None,
        approvals=None,
        references_provider=None,
    )

    outcome = _stage_script(ctx)

    assert outcome.result.status is StageStatus.COMPLETED
    written = json.loads((tmp_path / "script.json").read_text(encoding="utf-8"))
    assert written["length_warnings"]
    assert any("WORDS_ABOVE_MAX" in warning for warning in written["length_warnings"])
    assert "WORDS_ABOVE_MAX" in outcome.result.metrics["length_warnings"]
    assert outcome.result.metrics["length_warning_count"] == len(written["length_warnings"])
