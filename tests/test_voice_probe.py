"""probe-voices: the offline audit, the live audition and the voices.yaml lock rules."""

import base64
import json
import pathlib
import shutil

import pytest
import yaml

from engine.audio.providers import VoiceError
from engine.brain.transport import TransportError
from engine.cli import main
from engine.config import ConfigError, load_voices_config
from engine.contracts import AccountId
from engine.voice_probe import VoiceProbeError, VoiceProbeRequest, audit_voices, run_probe

SAMPLE_AUDIO = b"RIFFprobe-audio-bytes"


def _gemini_reply(audio: bytes = SAMPLE_AUDIO) -> dict:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/wav",
                                "data": base64.b64encode(audio).decode(),
                            }
                        }
                    ]
                }
            }
        ]
    }


@pytest.fixture()
def config_copy(tmp_path: pathlib.Path) -> pathlib.Path:
    target = tmp_path / "config"
    shutil.copytree(pathlib.Path("config"), target)
    return target


def _unlock(config_dir: pathlib.Path, voice_key: str) -> None:
    path = config_dir / "voices.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document[voice_key]["model"] = None
    document[voice_key]["voice_name"] = None
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


@pytest.fixture()
def unlocked_config(config_copy: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The shipped config is locked; the "not yet auditioned" paths need an unlocked copy."""
    _unlock(config_copy, "account_01")
    _unlock(config_copy, "account_02")
    monkeypatch.setenv("ENGINE_CONFIG_DIR", str(config_copy))
    return config_copy


def _lock(config_dir: pathlib.Path, voice_key: str, model: str, voice: str) -> None:
    path = config_dir / "voices.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document[voice_key]["model"] = model
    document[voice_key]["voice_name"] = voice
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def test_the_shipped_config_locks_both_voices() -> None:
    report = audit_voices()

    assert report["ok"] is True
    assert report["unlocked"] == []
    locked = {entry["account"]: entry for entry in report["accounts"]}
    assert locked["account_01_psychology"]["voice_name"] == "Charon"
    assert locked["account_02_storytelling"]["voice_name"] == "Algieba"
    for entry in locked.values():
        assert entry["model"] == "gemini-3.8-flash-tts"
        assert entry["blockers"] == []
        assert entry["notes"] == []


def test_the_strict_cli_flag_passes_on_the_locked_config(capsys) -> None:
    assert main(["probe-voices", "--strict", "--json"]) == 0

    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_the_audit_names_both_unlocked_profiles(unlocked_config: pathlib.Path) -> None:
    report = audit_voices()

    assert report["ok"] is False
    assert report["live"] is False
    assert report["unlocked"] == [account.value for account in AccountId]
    assert report["probe_order"] == ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
    assert len(report["prebuilt_voices"]) == 30
    assert "Charon" in report["audition_candidates"]
    for entry in report["accounts"]:
        assert entry["locked"] is False
        assert len(entry["blockers"]) == 1
        assert "voice_name is null" in entry["blockers"][0]
        assert "model is null" in entry["notes"][0]
        assert entry["lock_snippet"][0].startswith("voices.yaml#")


def test_a_null_model_is_a_note_not_a_blocker(config_copy: pathlib.Path) -> None:
    _lock(config_copy, "account_01", "gemini-3.8-flash-tts", "Charon")
    _lock(config_copy, "account_02", "gemini-3.8-flash-lite-tts", "Orus")
    path = config_copy / "voices.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["account_01"]["model"] = None
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    report = audit_voices(config_copy)

    assert report["ok"] is True
    entry = report["accounts"][0]
    assert entry["locked"] is True
    assert entry["blockers"] == []
    assert "model is null" in entry["notes"][0]
    assert entry["will_use_model"] == "gemini-3.8-flash-tts"


def test_the_audit_suggests_the_first_candidate_per_profile(
    unlocked_config: pathlib.Path,
) -> None:
    report = audit_voices(accounts=(AccountId.PSYCHOLOGY,))

    entry = report["accounts"][0]
    assert entry["account"] == "account_01_psychology"
    assert entry["voice_key"] == "account_01"
    assert entry["will_use_model"] == "gemini-3.8-flash-tts"
    assert entry["lock_snippet"] == [
        "voices.yaml#account_01:",
        "  model: gemini-3.8-flash-tts",
        "  voice_name: Charon",
    ]


def test_a_locked_profile_passes_the_audit(config_copy: pathlib.Path) -> None:
    _lock(config_copy, "account_01", "gemini-3.8-flash-tts", "Charon")
    _lock(config_copy, "account_02", "gemini-3.8-flash-lite-tts", "Orus")

    report = audit_voices(config_copy)

    assert report["ok"] is True
    assert report["unlocked"] == []
    assert "can start" in report["next_step"]
    locked = {entry["account"]: entry for entry in report["accounts"]}
    assert locked["account_02_storytelling"]["model"] == "gemini-3.8-flash-lite-tts"
    assert locked["account_02_storytelling"]["voice_name"] == "Orus"
    assert locked["account_01_psychology"]["blockers"] == []
    assert locked["account_01_psychology"]["notes"] == []


def test_one_locked_profile_still_reports_the_other(unlocked_config: pathlib.Path) -> None:
    _lock(unlocked_config, "account_01", "gemini-3.8-flash-tts", "Charon")

    report = audit_voices(unlocked_config)

    assert report["ok"] is False
    assert report["unlocked"] == ["account_02_storytelling"]


def test_a_voice_outside_the_prebuilt_list_is_refused(config_copy: pathlib.Path) -> None:
    _lock(config_copy, "account_01", "gemini-3.8-flash-tts", "NotAVoice")

    with pytest.raises(ConfigError, match="not one of the 30 prebuilt"):
        load_voices_config(config_copy)


def test_a_model_outside_the_probe_order_is_refused(config_copy: pathlib.Path) -> None:
    path = config_copy / "voices.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["account_01"]["model"] = "gemini-9-experimental"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="must come from"):
        load_voices_config(config_copy)


def test_an_audition_candidate_must_be_prebuilt(config_copy: pathlib.Path) -> None:
    path = config_copy / "voices.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["engines"]["gemini_tts"]["audition_candidates"].append("Ghost")
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="unknown: Ghost"):
        load_voices_config(config_copy)


def test_an_unknown_voice_cannot_be_probed() -> None:
    with pytest.raises(VoiceProbeError, match="not a prebuilt Gemini voice"):
        run_probe(VoiceProbeRequest(voice="NotAVoice"))


def test_an_unknown_model_cannot_be_pinned() -> None:
    with pytest.raises(VoiceProbeError, match="not in the probe order"):
        run_probe(VoiceProbeRequest(model="gemini-9-experimental"))


def test_the_offline_audit_is_the_default() -> None:
    report = run_probe(VoiceProbeRequest())

    assert report["live"] is False
    assert "spent_credit" not in report
    assert report["ok"] is True


def test_a_live_probe_without_a_key_names_the_variable(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(VoiceProbeError, match="GEMINI_API_KEY"):
        run_probe(
            VoiceProbeRequest(live=True, output_dir=tmp_path),
            transport=stub_transport([]),
            environ={},
        )


def test_a_live_probe_needs_a_voice_for_an_unlocked_profile(
    stub_transport, tmp_path: pathlib.Path, unlocked_config: pathlib.Path
) -> None:
    with pytest.raises(VoiceProbeError, match="no voice_name yet"):
        run_probe(
            VoiceProbeRequest(live=True, accounts=(AccountId.PSYCHOLOGY,), output_dir=tmp_path),
            transport=stub_transport([]),
            environ={"GEMINI_API_KEY": "env-only-key"},
        )


def test_a_live_probe_renders_one_sample_per_account(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([_gemini_reply(), _gemini_reply()])

    report = run_probe(
        VoiceProbeRequest(live=True, voice="Charon", output_dir=tmp_path / "probe"),
        transport=stub,
        environ={"GEMINI_API_KEY": "env-only-key"},
    )

    assert report["ok"] is True
    assert report["live"] is True
    assert report["spent_credit"] is True
    assert [sample["account"] for sample in report["samples"]] == [a.value for a in AccountId]
    for sample in report["samples"]:
        assert sample["voice_name"] == "Charon"
        assert sample["model"] == "gemini-3.8-flash-tts"
        assert pathlib.Path(sample["path"]).read_bytes() == SAMPLE_AUDIO
    assert "gemini-3.8-flash-tts" in stub.calls[0]["url"]


def test_a_live_probe_reports_the_fallback_model(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([TransportError("429 RESOURCE_EXHAUSTED"), _gemini_reply()])

    report = run_probe(
        VoiceProbeRequest(live=True, voice="Orus", accounts=(AccountId.PSYCHOLOGY,), output_dir=tmp_path),
        transport=stub,
        environ={"GEMINI_API_KEY": "env-only-key"},
    )

    sample = report["samples"][0]
    assert sample["model"] == "gemini-3.8-flash-lite-tts"
    assert sample["attempts"] == 2
    assert "429" in sample["fallback_reason"]


def test_a_live_probe_treats_a_read_timeout_as_retryable(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([TransportError("The read operation timed out"), _gemini_reply()])

    report = run_probe(
        VoiceProbeRequest(live=True, voice="Orus", accounts=(AccountId.PSYCHOLOGY,), output_dir=tmp_path),
        transport=stub,
        environ={"GEMINI_API_KEY": "env-only-key"},
    )

    sample = report["samples"][0]
    assert sample["model"] == "gemini-3.8-flash-lite-tts"
    assert sample["attempts"] == 2
    assert "timed out" in sample["fallback_reason"]


def test_a_live_probe_pins_the_requested_model(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([_gemini_reply()])

    report = run_probe(
        VoiceProbeRequest(
            live=True,
            voice="Fenrir",
            model="gemini-3.8-flash-lite-tts",
            accounts=(AccountId.PSYCHOLOGY,),
            output_dir=tmp_path,
        ),
        transport=stub,
        environ={"GEMINI_API_KEY": "env-only-key"},
    )

    assert report["samples"][0]["model"] == "gemini-3.8-flash-lite-tts"
    assert len(stub.calls) == 1


def test_a_live_failure_is_reported_as_a_probe_error(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([TransportError("403 API key not valid")])

    with pytest.raises(VoiceError, match="403"):
        run_probe(
            VoiceProbeRequest(
                live=True, voice="Charon", accounts=(AccountId.PSYCHOLOGY,), output_dir=tmp_path
            ),
            transport=stub,
            environ={"GEMINI_API_KEY": "bad"},
        )


def test_the_cli_prints_the_audit(capsys, unlocked_config: pathlib.Path) -> None:
    assert main(["probe-voices", "--json"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["unlocked"] == [account.value for account in AccountId]


def test_the_strict_cli_flag_exits_1_while_a_profile_is_unlocked(
    capsys, unlocked_config: pathlib.Path
) -> None:
    assert main(["probe-voices", "--strict", "--json"]) == 1

    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_the_cli_rejects_an_unknown_voice(capsys) -> None:
    assert main(["probe-voices", "--voice", "NotAVoice"]) == 2

    assert "not a prebuilt Gemini voice" in capsys.readouterr().err


def test_the_cli_text_form_lists_each_account_on_its_own_line(capsys) -> None:
    assert main(["probe-voices"]) == 0

    out = capsys.readouterr().out
    assert "accounts:" in out
    assert out.count("  - {") == 2
