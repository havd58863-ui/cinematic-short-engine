"""Offline voice-provider tests plus a real-FFmpeg mastering test."""

import base64
import pathlib
from collections.abc import Callable

import pytest

from engine.audio.mastering import master_audio
from engine.audio.providers import (
    GeminiTTSProvider,
    KokoroProvider,
    VoiceError,
    VoiceRequest,
    VoiceSynthesizer,
)
from engine.brain.transport import TransportError
from engine.config import load_voices_config
from engine.contracts import AccountId

PSYCH = AccountId.PSYCHOLOGY
AUDIO_BYTES = b"RIFF\x24\x00\x00\x00WAVEfmt "


def _profile(**overrides) -> dict:
    profile = dict(load_voices_config()["accounts"][PSYCH.value])
    profile.update(overrides)
    return profile


def _gemini_reply(audio: bytes = AUDIO_BYTES) -> dict:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(audio).decode()}}
                    ]
                }
            }
        ]
    }


def _request(tmp_path: pathlib.Path) -> VoiceRequest:
    return VoiceRequest(account=PSYCH, text="You wait for certainty.", output_path=tmp_path / "line.wav")


def test_gemini_needs_a_key_from_the_environment(stub_transport, tmp_path: pathlib.Path) -> None:
    provider = GeminiTTSProvider(load_voices_config(), transport=stub_transport([]), environ={})
    with pytest.raises(VoiceError, match="GEMINI_API_KEY"):
        provider.synthesize(_request(tmp_path), _profile(voice_name="Charon", model="gemini-3.8-flash-tts"))


def test_gemini_writes_the_returned_audio(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([_gemini_reply()])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "env-only-key"}
    )
    request = _request(tmp_path)
    profile = _profile(voice_name="Charon", model="gemini-3.8-flash-tts")

    result = provider.synthesize(request, profile)

    assert result.engine == "gemini_tts"
    assert result.voice == "Charon"
    assert result.bytes_written == len(AUDIO_BYTES)
    assert request.output_path.read_bytes() == AUDIO_BYTES
    assert "gemini-3.8-flash-tts:generateContent" in stub.calls[0]["url"]
    assert "key=env-only-key" in stub.calls[0]["url"]
    parts = stub.calls[0]["payload"]["contents"][0]["parts"]
    assert profile["style"] in parts[0]["text"]


def test_gemini_uses_the_probe_order_when_no_model_is_locked(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([_gemini_reply()])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GOOGLE_API_KEY": "env-only-key"}
    )

    provider.synthesize(_request(tmp_path), _profile(voice_name="Charon", model=None))

    assert "gemini-3.8-flash-tts:generateContent" in stub.calls[0]["url"]


def test_gemini_refuses_an_unauditioned_voice_or_empty_audio(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub_transport([]), environ={"GEMINI_API_KEY": "k"}
    )
    with pytest.raises(VoiceError, match="auditioned voice_name"):
        provider.synthesize(_request(tmp_path), _profile(voice_name=None, model="gemini-3.8-flash-tts"))

    empty = GeminiTTSProvider(
        load_voices_config(),
        transport=stub_transport([{"candidates": [{"content": {"parts": []}}]}]),
        environ={"GEMINI_API_KEY": "k"},
    )
    with pytest.raises(VoiceError, match="no inline audio"):
        empty.synthesize(_request(tmp_path), _profile(voice_name="Charon", model="m"))


def test_kokoro_refuses_without_owner_approval(stub_transport, tmp_path: pathlib.Path) -> None:
    provider = KokoroProvider(
        transport=stub_transport([]), environ={"KOKORO_BASE_URL": "http://kokoro:8880"}
    )
    with pytest.raises(VoiceError, match="emergency_fallback_only"):
        provider.synthesize(_request(tmp_path), _profile())


def test_router_never_falls_back_silently(stub_transport, tmp_path: pathlib.Path) -> None:
    synth = VoiceSynthesizer(
        transport=stub_transport([]), environ={"KOKORO_BASE_URL": "http://kokoro:8880"}
    )
    with pytest.raises(VoiceError, match="needs owner approval"):
        synth.synthesize(_request(tmp_path), model="gemini-3.8-flash-tts")


def test_router_uses_kokoro_only_when_approved(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([{"audio_base64": base64.b64encode(AUDIO_BYTES).decode()}])
    synth = VoiceSynthesizer(
        transport=stub,
        environ={"KOKORO_BASE_URL": "http://kokoro:8880"},
        allow_fallback=True,
    )
    request = _request(tmp_path)

    result = synth.synthesize(request, model="gemini-3.8-flash-tts")

    assert result.engine == "kokoro"
    assert result.fallback_reason is not None and "GEMINI_API_KEY" in result.fallback_reason
    assert stub.calls[0]["url"] == "http://kokoro:8880/synthesize"
    assert stub.calls[0]["payload"]["voice"] == "am_michael"
    assert request.output_path.read_bytes() == AUDIO_BYTES


def test_mastering_hits_the_house_target(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    quiet = make_tone(tmp_path / "quiet.wav", 3.0, gain_db=-28.0)

    result = master_audio(quiet, tmp_path / "mastered.wav")

    assert result.mode == "linear"
    assert result.lufs_before < -20
    assert result.lufs_after == pytest.approx(-14.0, abs=1.5)
    assert result.true_peak_dbtp <= -1.0
    assert pathlib.Path(result.path).is_file()


def test_mastering_handles_a_silent_source(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    silent = make_tone(tmp_path / "silent.wav", 2.0, silent=True)

    result = master_audio(silent, tmp_path / "silent_mastered.wav")

    assert result.mode == "dynamic"
    assert result.lufs_before == -99.0
    assert pathlib.Path(result.path).is_file()


def test_the_probe_order_drops_the_retired_model_and_falls_to_lite() -> None:
    order = load_voices_config()["engines"]["gemini_tts"]["model_probe_order"]

    assert order[0] == "gemini-3.8-flash-tts"
    assert order[1] == "gemini-3.8-flash-lite-tts"
    assert "gemini-3.1-flash-tts-preview" not in order


def test_gemini_falls_to_the_lite_model_when_the_first_is_over_quota(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([TransportError("429 RESOURCE_EXHAUSTED: quota"), _gemini_reply()])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "env-only-key"}
    )

    result = provider.synthesize(_request(tmp_path), _profile(voice_name="Charon", model=None))

    assert result.model == "gemini-3.8-flash-lite-tts"
    assert result.attempts == 2
    assert result.fallback_reason is not None and "429" in result.fallback_reason
    assert "gemini-3.8-flash-tts:generateContent" in stub.calls[0]["url"]
    assert "gemini-3.8-flash-lite-tts:generateContent" in stub.calls[1]["url"]
    assert _request(tmp_path).output_path.read_bytes() == AUDIO_BYTES


def test_gemini_does_not_switch_models_on_a_credential_error(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([TransportError("403 API key not valid")])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "bad"}
    )

    with pytest.raises(VoiceError, match="gemini-3.8-flash-tts"):
        provider.synthesize(_request(tmp_path), _profile(voice_name="Charon", model=None))

    assert len(stub.calls) == 1


def test_every_candidate_failing_still_names_the_last_error(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport(
        [TransportError("429 quota"), TransportError("429 quota")]
    )
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "k"}
    )

    with pytest.raises(VoiceError, match="flash-lite-tts"):
        provider.synthesize(_request(tmp_path), _profile(voice_name="Charon", model=None))

    assert len(stub.calls) == 2


def test_a_locked_model_keeps_the_quota_fallback(tmp_path: pathlib.Path, stub_transport) -> None:
    stub = stub_transport([TransportError("429 quota"), _gemini_reply()])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "k"}
    )

    result = provider.synthesize(
        _request(tmp_path), _profile(voice_name="Charon", model="gemini-3.8-flash-tts")
    )

    assert len(stub.calls) == 2
    assert result.model == "gemini-3.8-flash-lite-tts"
    assert result.attempts == 2
    assert "429" in result.fallback_reason


def test_an_explicit_model_never_probes(tmp_path: pathlib.Path, stub_transport) -> None:
    stub = stub_transport([TransportError("429 quota")])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "k"}
    )

    with pytest.raises(VoiceError, match="gemini-3.8-flash-lite-tts"):
        provider.synthesize(
            _request(tmp_path),
            _profile(voice_name="Charon", model=None),
            model="gemini-3.8-flash-lite-tts",
        )

    assert len(stub.calls) == 1


def test_a_locked_model_stops_on_a_credential_error(tmp_path: pathlib.Path, stub_transport) -> None:
    stub = stub_transport([TransportError("403 API key not valid")])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "k"}
    )

    with pytest.raises(VoiceError, match="403"):
        provider.synthesize(
            _request(tmp_path), _profile(voice_name="Charon", model="gemini-3.8-flash-tts")
        )

    assert len(stub.calls) == 1


def test_mastering_keeps_the_whole_performance_and_adds_a_tail(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    from engine.audio.library import probe_audio

    spoken = make_tone(tmp_path / "line.wav", 2.0)

    result = master_audio(spoken, tmp_path / "mastered.wav")

    assert result.tail_pad_seconds == pytest.approx(0.6)
    assert result.fade_out_seconds == pytest.approx(0.15)
    assert result.duration_seconds == pytest.approx(2.6, abs=0.02)
    assert probe_audio(pathlib.Path(result.path)) == pytest.approx(2.6, abs=0.05)


def test_the_mastering_chain_pads_then_fades_and_never_trims_the_end(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import engine.audio.mastering as mastering

    spoken = make_tone(tmp_path / "line.wav", 2.0)
    real = mastering.run_media_command
    commands: list[list[str]] = []

    class Stop(Exception):
        pass

    def record(command, cwd=None):
        if "null" in command:  # the loudness measurement pass runs for real
            return real(command, cwd=cwd)
        commands.append(list(command))
        raise Stop

    monkeypatch.setattr(mastering, "run_media_command", record)

    with pytest.raises(Stop):
        master_audio(spoken, tmp_path / "mastered.wav")

    command = commands[0]
    chain = command[command.index("-af") + 1]
    assert "apad=pad_dur=0.600" in chain
    assert "afade=t=out:st=2.450:d=0.150" in chain
    # No back-end cut and no silenceremove: the closing word is spoken in full.
    assert "silenceremove" not in chain
    assert "atrim" not in chain
    assert "-t" not in command
    assert "-shortest" not in command


def test_the_stub_voice_is_not_cut_to_a_strict_length(tmp_path: pathlib.Path) -> None:
    from engine.audio.library import probe_audio
    from engine.audio.providers import StubTTSProvider

    request = VoiceRequest(
        account=PSYCH,
        text="Move first. The certainty follows.",
        output_path=tmp_path / "stub.wav",
        seconds=1.5,
    )

    StubTTSProvider().synthesize(request)

    assert probe_audio(request.output_path) == pytest.approx(1.5, abs=0.02)
