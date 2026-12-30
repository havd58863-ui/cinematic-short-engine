import pathlib
import shutil

import pytest
import yaml

from engine.config import (
    ACCOUNT_FILES,
    ConfigError,
    list_accounts,
    load_account,
    load_audio_assets_config,
    load_cross_account_terms,
    load_models_config,
    load_quality_gates_config,
    load_reactor_config,
    load_references_config,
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
    assert result["schema_versions"] == {
        "models": 1,
        "voices": 1,
        "quality_gates": 1,
        "reactor": 1,
        "references": 1,
        "audio_assets": 1,
    }
    assert result["reactor"]["default_model"] == "reactor/longlive-v2"
    assert result["references"]["default_model"] == "@cf/black-forest-labs/flux-2-klein-4b"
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


def test_audio_assets_config_keeps_the_bed_under_the_voice() -> None:
    assets = load_audio_assets_config()
    assert assets["music"]["bed_gain_db"] == -20.0
    assert assets["music"]["ducking"] == "sidechain"
    assert set(assets["licenses"]["allow"]) == {"cc0", "pdm", "by", "by-sa"}
    assert "by-nc" in assets["licenses"]["forbid"]
    assert set(assets["music"]["queries"]) == set(ACCOUNT_FILES)
    assert set(assets["sfx"]["cues"]) <= set(ACCOUNT_FILES)


def test_audio_assets_config_rejects_a_loud_bed(config_copy: pathlib.Path) -> None:
    path = config_copy / "audio_assets.yaml"

    def mutate(document: dict) -> None:
        document["music"]["bed_gain_db"] = -8

    _rewrite(path, mutate)
    with pytest.raises(ConfigError, match="bed_gain_db"):
        load_audio_assets_config(config_copy)


def test_audio_assets_config_rejects_a_non_commercial_licence(config_copy: pathlib.Path) -> None:
    path = config_copy / "audio_assets.yaml"

    def mutate(document: dict) -> None:
        document["licenses"]["allow"] = ["cc0", "by-nc"]
        document["licenses"]["forbid"] = ["sampling+"]

    _rewrite(path, mutate)
    with pytest.raises(ConfigError, match="commercially usable"):
        load_audio_assets_config(config_copy)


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


def test_reactor_policy_loads_the_economy_models() -> None:
    config = load_reactor_config()

    assert config["default_model"] == "reactor/longlive-v2"
    assert config["reference_model"] == "reactor/helios"
    assert config["models"]["reactor/helios"]["references"] == "image_b64"
    assert config["models"]["reactor/longlive-v2"]["prompt_command"] == "set_shot"
    assert config["session"]["max_sessions_per_token"] == 1
    assert config["session"]["max_session_seconds"] == pytest.approx(90.0)
    assert config["budget"]["max_usd_per_shot"] == pytest.approx(0.30)
    assert config["api"]["base_url"] == "https://api.reactor.inc"


def _edit_reactor(config_copy: pathlib.Path, mutate) -> pathlib.Path:
    path = config_copy / "reactor.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(document)
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return config_copy


def test_reactor_refuses_a_default_off_the_cheapest_tier(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["video"]["economy"]["reactor/longlive-v2"]["cost_per_minute_usd"] = 0.05
        document["video"]["default_model"] = "reactor/helios"

    with pytest.raises(ConfigError, match="cheapest tier"):
        load_reactor_config(_edit_reactor(config_copy, mutate))


def test_reactor_refuses_a_locked_account_that_does_not_exist(
    config_copy: pathlib.Path,
) -> None:
    def mutate(document: dict) -> None:
        document["video"]["capacity_fallback"]["locked_accounts"] = ["account_09_unknown"]

    with pytest.raises(ConfigError, match="unknown account"):
        load_reactor_config(_edit_reactor(config_copy, mutate))


def test_reactor_refuses_a_multi_session_token(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["session"]["max_sessions_per_token"] = 5

    with pytest.raises(ConfigError, match="must stay 1"):
        load_reactor_config(_edit_reactor(config_copy, mutate))


def test_reactor_refuses_a_reference_model_without_image_support(
    config_copy: pathlib.Path,
) -> None:
    def mutate(document: dict) -> None:
        document["video"]["reference_model"] = "reactor/longlive-v2"

    with pytest.raises(ConfigError, match="cannot accept reference images"):
        load_reactor_config(_edit_reactor(config_copy, mutate))


def test_reactor_refuses_a_model_outside_the_economy_list(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["video"]["default_model"] = "reactor/fast-h3-omni"

    with pytest.raises(ConfigError, match="not in video.economy"):
        load_reactor_config(_edit_reactor(config_copy, mutate))


def test_reactor_refuses_a_token_that_expires_before_the_session_cap(
    config_copy: pathlib.Path,
) -> None:
    def mutate(document: dict) -> None:
        document["session"]["token_lifetime_seconds"] = 10

    with pytest.raises(ConfigError, match="must outlast"):
        load_reactor_config(_edit_reactor(config_copy, mutate))


def test_references_config_loads_the_live_models() -> None:
    config = load_references_config()

    assert config["cloudflare"]["default_model"] == "@cf/black-forest-labs/flux-2-klein-4b"
    assert config["cloudflare"]["account_env"] == "CLOUDFLARE_ACCOUNT_ID"
    assert config["cloudflare"]["token_env"] == "CLOUDFLARE_API_TOKEN"
    assert set(config["cloudflare"]["models"]) == {
        "@cf/black-forest-labs/flux-2-klein-4b",
        "@cf/black-forest-labs/flux-2-klein-9b",
        "@cf/black-forest-labs/flux-1-schnell",
    }
    schnell = config["cloudflare"]["models"]["@cf/black-forest-labs/flux-1-schnell"]
    assert schnell["steps"] == 4
    assert schnell["transport"] == "json"
    klein = config["cloudflare"]["models"]["@cf/black-forest-labs/flux-2-klein-4b"]
    assert klein["transport"] == "multipart"
    assert klein["steps"] is None
    assert (klein["width"], klein["height"]) == (1024, 1024)


def _edit_references(config_copy: pathlib.Path, mutate) -> pathlib.Path:
    path = config_copy / "references.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(document)
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return config_copy


def test_references_refuses_a_default_outside_the_model_list(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["cloudflare"]["default_model"] = "@cf/black-forest-labs/flux-9-ultra"

    with pytest.raises(ConfigError, match="not in the model list"):
        load_references_config(_edit_references(config_copy, mutate))


def test_references_refuses_a_model_without_the_cloudflare_prefix(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["cloudflare"]["models"]["flux-1-schnell"] = {"steps": None}

    with pytest.raises(ConfigError, match="must start with @cf/"):
        load_references_config(_edit_references(config_copy, mutate))


def test_references_refuses_steps_outside_the_documented_range(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["cloudflare"]["models"]["@cf/black-forest-labs/flux-1-schnell"]["steps"] = 12

    with pytest.raises(ConfigError, match="within 1..8"):
        load_references_config(_edit_references(config_copy, mutate))


def test_references_refuses_an_unknown_transport(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["cloudflare"]["models"]["@cf/black-forest-labs/flux-1-schnell"]["transport"] = "grpc"

    with pytest.raises(ConfigError, match="transport must be one of"):
        load_references_config(_edit_references(config_copy, mutate))


def test_references_refuses_steps_on_a_multipart_model(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["cloudflare"]["models"]["@cf/black-forest-labs/flux-2-klein-4b"]["steps"] = 4

    with pytest.raises(ConfigError, match="fix steps at 4"):
        load_references_config(_edit_references(config_copy, mutate))


def test_references_refuses_a_dimension_outside_the_range(config_copy: pathlib.Path) -> None:
    def mutate(document: dict) -> None:
        document["cloudflare"]["models"]["@cf/black-forest-labs/flux-2-klein-9b"]["width"] = 0

    with pytest.raises(ConfigError, match="width must be an integer within 1..4096"):
        load_references_config(_edit_references(config_copy, mutate))


def test_the_probe_order_replaces_the_retired_tts_model(config_copy: pathlib.Path) -> None:
    order = load_voices_config(config_copy)["engines"]["gemini_tts"]["model_probe_order"]

    assert order == ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]


def test_a_retired_tts_model_is_refused(config_copy: pathlib.Path) -> None:
    _rewrite(
        config_copy / "voices.yaml",
        lambda document: document["engines"]["gemini_tts"].__setitem__(
            "model_probe_order", ["gemini-3.8-flash-tts", "gemini-3.1-flash-tts-preview"]
        ),
    )

    with pytest.raises(ConfigError, match="2027-01-30"):
        load_voices_config(config_copy)


def test_a_repeated_probe_model_is_refused(config_copy: pathlib.Path) -> None:
    _rewrite(
        config_copy / "voices.yaml",
        lambda document: document["engines"]["gemini_tts"].__setitem__(
            "model_probe_order", ["gemini-3.8-flash-tts", "gemini-3.8-flash-tts"]
        ),
    )

    with pytest.raises(ConfigError, match="must not repeat"):
        load_voices_config(config_copy)


def test_the_run_budget_is_read_and_must_cover_one_shot() -> None:
    budget = load_reactor_config()["budget"]

    assert budget == {"max_usd_per_shot": 0.30, "max_usd_per_run": 0.90}


def test_a_run_ceiling_below_one_shot_is_refused(config_copy: pathlib.Path) -> None:
    _rewrite(
        config_copy / "reactor.yaml",
        lambda document: document["budget"].__setitem__("max_usd_per_run", 0.10),
    )

    with pytest.raises(ConfigError, match="max_usd_per_run"):
        load_reactor_config(config_copy)


def test_only_the_image_model_accepts_one_reference(config_copy: pathlib.Path) -> None:
    economy = load_reactor_config()["models"]

    assert economy["reactor/longlive-v2"]["max_references"] == 0
    assert economy["reactor/helios"]["max_references"] == 1


def test_a_reference_limit_that_contradicts_the_mode_is_refused(config_copy: pathlib.Path) -> None:
    _rewrite(
        config_copy / "reactor.yaml",
        lambda document: document["video"]["economy"]["reactor/longlive-v2"].__setitem__(
            "max_references", 1
        ),
    )

    with pytest.raises(ConfigError, match="must be 0 when references is 'none'"):
        load_reactor_config(config_copy)
