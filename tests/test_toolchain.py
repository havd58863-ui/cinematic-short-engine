import pytest

from engine import toolchain
from engine.cli import main
from engine.config import ConfigError
from engine.toolchain import SECRET_ENV_NAMES, _module_present, diagnose, validate_toolchain_manifest


def test_module_present_never_raises_on_missing_dotted_parent() -> None:
    assert _module_present("definitely_missing_parent.child") is False
    assert _module_present("json") is True


def test_toolchain_manifest_is_consistent() -> None:
    result = validate_toolchain_manifest()
    assert result["ok"] is True
    assert "openmontage" in result["tool_ids"]
    assert "reactor_sdk" in result["tool_ids"]
    assert "ollama" in result["tool_ids"]
    assert "media" in result["image_profiles"]


def test_strict_profile_fails_on_missing_module(monkeypatch) -> None:
    monkeypatch.setattr(toolchain, "_module_present", lambda name: name in {"prefect", "pydantic"})
    result = diagnose(profile="core")
    assert result["strict"]["ok"] is False
    assert "trendspy" in result["strict"]["missing_modules"]
    assert result["strict"]["missing_binaries"] == []


def test_strict_profile_passes_when_everything_is_present(monkeypatch) -> None:
    monkeypatch.setattr(toolchain, "_module_present", lambda name: True)
    monkeypatch.setattr(toolchain.shutil, "which", lambda name: f"/usr/bin/{name}")
    result = diagnose(profile="media")
    assert result["strict"]["ok"] is True
    assert "pedalboard_pyloudnorm" in result["strict"]["required_tools"]


def test_unknown_profile_is_named() -> None:
    with pytest.raises(ConfigError):
        diagnose(profile="does-not-exist")


def test_cli_strict_exit_codes(monkeypatch) -> None:
    monkeypatch.setattr(toolchain, "_module_present", lambda name: False)
    assert main(["doctor", "--strict", "--profile", "core", "--json"]) == 1
    monkeypatch.setattr(toolchain, "_module_present", lambda name: True)
    assert main(["doctor", "--strict", "--profile", "core", "--json"]) == 0


def test_doctor_never_exposes_secret_values(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "must-not-be-printed")
    result = diagnose()
    assert result["secrets_present"]["GEMINI_API_KEY"] is True
    assert set(result["secrets_present"]) == set(SECRET_ENV_NAMES)
    assert "must-not-be-printed" not in repr(result)
