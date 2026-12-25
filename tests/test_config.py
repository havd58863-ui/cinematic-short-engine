import pathlib
import shutil

import pytest
import yaml

from engine.config import (
    ConfigError,
    list_accounts,
    load_account,
    load_cross_account_terms,
    load_models_config,
    load_quality_gates_config,
    load_voices_config,
    validate_configuration,
)


def test_both_accounts_are_present_and_distinct() -> None:
    assert list_accounts() == [
        "account_01_psychology",
        "account_02_storytelling",
    ]
    first = load_account("account_01_psychology")
    second = load_account("account_02_storytelling")
    assert first["name"] != second["name"]
    assert second["visual"]["ai_first"] is True
    assert first["language"]["voice"] == "en"
    assert second["language"]["voice"] == "en"


def test_configuration_validation_passes() -> None:
    result = validate_configuration()
    assert result["ok"] is True
    assert result["technical_master"] == {"resolution": [1080, 1920], "fps": 30}
    assert result["schema_versions"] == {"models": 1, "voices": 1, "quality_gates": 1}
    assert "@sha256:" in result["writer_model"]


@pytest.fixture()
def config_copy(tmp_path: pathlib.Path) -> pathlib.Path:
    target = tmp_path / "config"
    shutil.copytree(pathlib.Path("config"), target)
    return target


def _rewrite(path: pathlib.Path, mutate) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def test_models_config_pins_every_production_role() -> None:
    models = load_models_config()
    assert models["schema_version"] == 1
    assert models["base_url_env"] == "OLLAMA_BASE_URL"
    assert "@sha256:" in models["selected"]["writer"]
    assert models["generation"] == {"format": "json", "temperature": 0.35, "max_retries": 2}
    smoke = models["smoke_only_model"].split("@", 1)[0]
    assert all(model.split("@", 1)[0] != smoke for model in models["selected"].values())


def test_models_config_rejects_unpinned_selection(config_copy: pathlib.Path) -> None:
    path = config_copy / "models.yaml"

    def mutate(document: dict) -> None:
        document["ollama"]["selected"]["writer"] = "gemma4:12b"

    _rewrite(path, mutate)
    with pytest.raises(ConfigError, match="pinned by digest"):
        load_models_config(config_copy)


def test_voices_config_covers_both_accounts() -> None:
    voices = load_voices_config()
    assert voices["engines"]["kokoro"]["role"] == "emergency_fallback_only"
    assert voices["engines"]["gemini_tts"]["model_probe_order"]
    assert set(voices["accounts"]) == {"account_01_psychology", "account_02_storytelling"}
    for profile in voices["accounts"].values():
        assert profile["engine"] == "gemini_tts"
        assert profile["language"] == "en"
        assert profile["fallback"]["engine"] == "kokoro"
        assert 0 < profile["fallback"]["speed"] <= 2


def test_voices_config_rejects_fallback_as_primary(config_copy: pathlib.Path) -> None:
    path = config_copy / "voices.yaml"

    def mutate(document: dict) -> None:
        document["account_01"]["engine"] = "kokoro"

    _rewrite(path, mutate)
    with pytest.raises(ConfigError, match="gemini_tts"):
        load_voices_config(config_copy)


def test_quality_gates_config_locks_the_house_master() -> None:
    quality = load_quality_gates_config()
    assert quality["technical"]["resolution"] == [1080, 1920]
    assert quality["technical"]["fps"] == 30
    assert quality["technical"]["loudness_target_lufs"] == -14.0
    assert quality["technical"]["true_peak_dbtp_max"] == -1.0
    assert quality["content"]["every_shot_needs_why"] is True
    assert "final_video" in quality["human_approvals"]


def test_quality_gates_config_rejects_a_silent_flag(config_copy: pathlib.Path) -> None:
    path = config_copy / "quality_gates.yaml"

    def mutate(document: dict) -> None:
        document["content"]["account_dna_check"] = False

    _rewrite(path, mutate)
    with pytest.raises(ConfigError, match="account_dna_check"):
        load_quality_gates_config(config_copy)


def test_unsupported_schema_version_is_named(config_copy: pathlib.Path) -> None:
    path = config_copy / "quality_gates.yaml"

    def mutate(document: dict) -> None:
        document["schema_version"] = 2

    _rewrite(path, mutate)
    with pytest.raises(ConfigError, match="schema_version 2 is unsupported"):
        load_quality_gates_config(config_copy)


def test_missing_schema_version_defaults_to_supported(config_copy: pathlib.Path) -> None:
    path = config_copy / "voices.yaml"

    def mutate(document: dict) -> None:
        document.pop("schema_version", None)

    _rewrite(path, mutate)
    assert load_voices_config(config_copy)["schema_version"] == 1


def test_cross_account_terms_cover_every_rule() -> None:
    for account_id in ("account_01_psychology", "account_02_storytelling"):
        terms = load_cross_account_terms(account_id)
        rules = {entry["rule"] for entry in terms}
        assert len(rules) >= 1
        assert all(entry["term"] == entry["term"].lower() for entry in terms)


def test_cross_account_terms_must_map_to_an_existing_rule(config_copy: pathlib.Path) -> None:
    path = config_copy / "accounts" / "account_01_psychology.yaml"

    def mutate(document: dict) -> None:
        document["cross_account_terms"][0]["rule"] = 99

    _rewrite(path, mutate)
    with pytest.raises(ConfigError, match="only 3 rules exist"):
        load_cross_account_terms("account_01_psychology", config_copy)
