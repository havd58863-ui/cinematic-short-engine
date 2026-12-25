"""Configuration loading and two-account DNA separation checks.

Every YAML file the engine trusts is read through one explicit function that
validates the document before returning a normalized view. Callers never read
raw YAML directly, so a drifted or hand-edited file fails by name instead of
reaching generation.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any

import yaml

ACCOUNT_FILES: dict[str, str] = {
    "account_01_psychology": "account_01_psychology.yaml",
    "account_02_storytelling": "account_02_storytelling.yaml",
}

# voices.yaml predates full account ids; this mapping is the only place that knows both.
VOICE_ACCOUNT_KEYS: dict[str, str] = {
    "account_01_psychology": "account_01",
    "account_02_storytelling": "account_02",
}

# A retired model answers only until its shutdown date; a profile that still
# lists one is refused here rather than failing on the first paid run.
RETIRED_TTS_MODELS: dict[str, str] = {
    "gemini-3.1-flash-tts-preview": "retired on 2027-01-30; use gemini-3.8-flash-lite-tts",
}

SUPPORTED_SCHEMA_VERSION = 1


class ConfigError(RuntimeError):
    """Raised when repository configuration is missing or internally inconsistent."""


def find_config_dir(explicit: str | pathlib.Path | None = None) -> pathlib.Path:
    """Locate the repository config directory without depending on the install layout."""
    candidates: list[pathlib.Path] = []
    if explicit:
        candidates.append(pathlib.Path(explicit))
    if os.getenv("ENGINE_CONFIG_DIR"):
        candidates.append(pathlib.Path(os.environ["ENGINE_CONFIG_DIR"]))

    cwd = pathlib.Path.cwd().resolve()
    candidates.extend(parent / "config" for parent in (cwd, *cwd.parents))
    candidates.append(pathlib.Path(__file__).resolve().parents[2] / "config")

    for candidate in candidates:
        if (candidate / "accounts").is_dir():
            return candidate
    raise ConfigError("Could not locate config/accounts; set ENGINE_CONFIG_DIR.")


def load_yaml(path: pathlib.Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Missing configuration file: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"Expected a YAML mapping in {path}")
    return value


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a mapping")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be non-empty text")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be a number")
    return float(value)


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{label} must be a non-empty list of strings")
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{label} must contain only non-empty strings")
    return value


def _check_schema_version(path: pathlib.Path, document: dict[str, Any]) -> int:
    """Return the document schema version; a missing key means the supported version."""
    version = document.get("schema_version", SUPPORTED_SCHEMA_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ConfigError(f"{path.name} schema_version must be an integer, got {version!r}")
    if version != SUPPORTED_SCHEMA_VERSION:
        raise ConfigError(
            f"{path.name} schema_version {version} is unsupported; this engine reads version "
            f"{SUPPORTED_SCHEMA_VERSION}"
        )
    return version


def list_accounts(config_dir: str | pathlib.Path | None = None) -> list[str]:
    root = find_config_dir(config_dir)
    present: list[str] = []
    for account_id, filename in ACCOUNT_FILES.items():
        if (root / "accounts" / filename).is_file():
            present.append(account_id)
    return present


def load_account(
    account_id: str,
    config_dir: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    try:
        filename = ACCOUNT_FILES[account_id]
    except KeyError as exc:
        valid = ", ".join(sorted(ACCOUNT_FILES))
        raise ConfigError(f"Unknown account '{account_id}'. Valid accounts: {valid}") from exc
    root = find_config_dir(config_dir)
    account = load_yaml(root / "accounts" / filename)
    if account.get("id") != account_id:
        raise ConfigError(
            f"Account file {filename} declares id={account.get('id')!r}, expected {account_id!r}"
        )
    return account


def load_cross_account_terms(
    account_id: str,
    config_dir: str | pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve the concrete forbidden terms behind each cross_account_forbidden rule.

    Each account declares `cross_account_terms: [{term, rule}]` where `rule` is the
    1-based index of the prose rule in `cross_account_forbidden`, so the detection
    vocabulary cannot drift away from the DNA rule it enforces.
    """
    account = load_account(account_id, config_dir)
    rules = _string_list(
        account.get("cross_account_forbidden"),
        f"{account_id}.cross_account_forbidden",
    )
    raw_terms = account.get("cross_account_terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ConfigError(f"{account_id} must declare cross_account_terms for its forbidden rules")

    terms: list[dict[str, Any]] = []
    covered: set[int] = set()
    for entry in raw_terms:
        entry = _mapping(entry, f"{account_id}.cross_account_terms entry")
        term = _text(entry.get("term"), f"{account_id}.cross_account_terms.term").strip().lower()
        rule_index = entry.get("rule")
        if isinstance(rule_index, bool) or not isinstance(rule_index, int):
            raise ConfigError(f"{account_id}.cross_account_terms[{term}] rule must be an integer index")
        if not 1 <= rule_index <= len(rules):
            raise ConfigError(
                f"{account_id}.cross_account_terms[{term}] points at rule {rule_index}, "
                f"but only {len(rules)} rules exist"
            )
        covered.add(rule_index)
        terms.append({"term": term, "rule": rules[rule_index - 1]})

    uncovered = [rules[index - 1] for index in range(1, len(rules) + 1) if index not in covered]
    if uncovered:
        raise ConfigError(
            f"{account_id}.cross_account_terms leaves rules without any detectable term: {uncovered}"
        )
    return terms


def load_models_config(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load the LLM policy: smoke model, candidate roles and digest-pinned selections."""
    root = find_config_dir(config_dir)
    path = root / "models.yaml"
    document = load_yaml(path)
    version = _check_schema_version(path, document)

    ollama = _mapping(document.get("ollama"), "models.yaml#ollama")
    base_url_env = _text(ollama.get("base_url_env"), "models.yaml#ollama.base_url_env")
    smoke_model = _text(ollama.get("smoke_only_model"), "models.yaml#ollama.smoke_only_model")

    candidates = _mapping(
        ollama.get("production_candidates"), "models.yaml#ollama.production_candidates"
    )
    for role, models in candidates.items():
        if models:
            _string_list(models, f"models.yaml#ollama.production_candidates.{role}")

    selected = _mapping(ollama.get("selected"), "models.yaml#ollama.selected")
    pinned: dict[str, str] = {}
    for role, model in selected.items():
        if role not in candidates:
            # Documentation keys such as locked_via / digest_change_rule live beside roles.
            _text(model, f"models.yaml#ollama.selected.{role}")
            continue
        if model is None:
            continue
        model = _text(model, f"models.yaml#ollama.selected.{role}")
        if "@sha256:" not in model:
            raise ConfigError(
                f"models.yaml#ollama.selected.{role} must be pinned by digest "
                "(name@sha256:<digest>), never by a moving tag"
            )
        pinned[role] = model
    if "writer" not in pinned:
        raise ConfigError("models.yaml#ollama.selected.writer must name the production writer model")

    smoke_name = smoke_model.split("@", 1)[0]
    if any(model.split("@", 1)[0] == smoke_name for model in pinned.values()):
        raise ConfigError(
            f"models.yaml selects the smoke-only model {smoke_name!r} for production; "
            "it exists only to prove the structured-JSON path"
        )

    defaults = _mapping(ollama.get("generation_defaults"), "models.yaml#ollama.generation_defaults")
    if defaults.get("format") != "json":
        raise ConfigError("models.yaml#ollama.generation_defaults.format must be 'json'")
    temperature = _number(
        defaults.get("temperature"), "models.yaml#ollama.generation_defaults.temperature"
    )
    if not 0 <= temperature <= 1:
        raise ConfigError("models.yaml#ollama.generation_defaults.temperature must be within [0, 1]")
    max_retries = defaults.get("max_retries")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ConfigError(
            "models.yaml#ollama.generation_defaults.max_retries must be an integer >= 0"
        )

    return {
        "schema_version": version,
        "base_url_env": base_url_env,
        "smoke_only_model": smoke_model,
        "production_candidates": {role: list(models or []) for role, models in candidates.items()},
        "selected": pinned,
        "generation": {
            "format": "json",
            "temperature": temperature,
            "max_retries": max_retries,
        },
    }


def load_voices_config(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load voice profiles keyed by full account id, with the fallback policy enforced."""
    root = find_config_dir(config_dir)
    path = root / "voices.yaml"
    document = load_yaml(path)
    version = _check_schema_version(path, document)

    engines = _mapping(document.get("engines"), "voices.yaml#engines")
    gemini = _mapping(engines.get("gemini_tts"), "voices.yaml#engines.gemini_tts")
    probe_order = _string_list(
        gemini.get("model_probe_order"), "voices.yaml#engines.gemini_tts.model_probe_order"
    )
    if len(set(probe_order)) != len(probe_order):
        raise ConfigError("voices.yaml#engines.gemini_tts.model_probe_order must not repeat a model")
    retired = [model for model in probe_order if model in RETIRED_TTS_MODELS]
    if retired:
        raise ConfigError(
            "voices.yaml#engines.gemini_tts.model_probe_order lists "
            + ", ".join(f"{model} ({RETIRED_TTS_MODELS[model]})" for model in retired)
        )
    kokoro = _mapping(engines.get("kokoro"), "voices.yaml#engines.kokoro")
    if kokoro.get("role") != "emergency_fallback_only":
        raise ConfigError(
            "voices.yaml#engines.kokoro.role must stay 'emergency_fallback_only'; "
            "the fallback is announced only with owner approval"
        )
    prebuilt = _string_list(
        gemini.get("prebuilt_voices"), "voices.yaml#engines.gemini_tts.prebuilt_voices"
    )
    if len(set(prebuilt)) != len(prebuilt):
        raise ConfigError("voices.yaml#engines.gemini_tts.prebuilt_voices must not repeat a name")
    candidates = _string_list(
        gemini.get("audition_candidates"), "voices.yaml#engines.gemini_tts.audition_candidates"
    )
    outside = [name for name in candidates if name not in prebuilt]
    if outside:
        raise ConfigError(
            "voices.yaml#engines.gemini_tts.audition_candidates must come from prebuilt_voices; "
            f"unknown: {', '.join(outside)}"
        )

    accounts: dict[str, dict[str, Any]] = {}
    for account_id, voice_key in VOICE_ACCOUNT_KEYS.items():
        profile = _mapping(document.get(voice_key), f"voices.yaml#{voice_key}")
        if profile.get("engine") != "gemini_tts":
            raise ConfigError(f"voices.yaml#{voice_key}.engine must be 'gemini_tts' (primary engine)")
        if profile.get("language") != "en":
            raise ConfigError(f"voices.yaml#{voice_key}.language must be 'en'")
        style = _text(profile.get("style"), f"voices.yaml#{voice_key}.style")
        voice_name = profile.get("voice_name")
        if voice_name is not None and not isinstance(voice_name, str):
            raise ConfigError(f"voices.yaml#{voice_key}.voice_name must be text or null")
        if voice_name is not None and voice_name not in prebuilt:
            raise ConfigError(
                f"voices.yaml#{voice_key}.voice_name {voice_name!r} is not one of the "
                f"{len(prebuilt)} prebuilt Gemini voices"
            )
        model = profile.get("model")
        if model is not None:
            if not isinstance(model, str):
                raise ConfigError(f"voices.yaml#{voice_key}.model must be text or null")
            if model not in probe_order:
                raise ConfigError(
                    f"voices.yaml#{voice_key}.model {model!r} must come from "
                    "engines.gemini_tts.model_probe_order"
                )

        fallback = _mapping(profile.get("fallback"), f"voices.yaml#{voice_key}.fallback")
        if fallback.get("engine") != "kokoro":
            raise ConfigError(f"voices.yaml#{voice_key}.fallback.engine must be 'kokoro'")
        fallback_voice = _text(
            fallback.get("voice_name"), f"voices.yaml#{voice_key}.fallback.voice_name"
        )
        speed = _number(fallback.get("speed"), f"voices.yaml#{voice_key}.fallback.speed")
        if not 0 < speed <= 2:
            raise ConfigError(f"voices.yaml#{voice_key}.fallback.speed must be within (0, 2]")

        accounts[account_id] = {
            "engine": "gemini_tts",
            "model": model,
            "voice_name": voice_name,
            "language": "en",
            "style": style,
            "fallback": {"engine": "kokoro", "voice_name": fallback_voice, "speed": speed},
        }

    return {
        "schema_version": version,
        "engines": {
            "gemini_tts": {
                "model_probe_order": probe_order,
                "prebuilt_voices": prebuilt,
                "audition_candidates": candidates,
            },
            "kokoro": {"role": kokoro["role"], "version": kokoro.get("version")},
        },
        "accounts": accounts,
    }


def load_quality_gates_config(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load the technical/content gates that must stay fixed for the house master."""
    root = find_config_dir(config_dir)
    path = root / "quality_gates.yaml"
    document = load_yaml(path)
    version = _check_schema_version(path, document)

    technical = _mapping(document.get("technical"), "quality_gates.yaml#technical")
    resolution = technical.get("resolution")
    if resolution != [1080, 1920]:
        raise ConfigError(
            "quality_gates.yaml#technical.resolution must stay [1080, 1920] unless the DNA is versioned"
        )
    if technical.get("fps") != 30:
        raise ConfigError("quality_gates.yaml#technical.fps must stay 30 unless the DNA is versioned")
    audio = _mapping(technical.get("audio"), "quality_gates.yaml#technical.audio")
    if audio.get("channels") != 2:
        raise ConfigError("quality_gates.yaml#technical.audio.channels must be 2 (stereo master)")
    if audio.get("production_rate") != 48000:
        raise ConfigError("quality_gates.yaml#technical.audio.production_rate must be 48000")

    loudness = _mapping(
        technical.get("loudness_lufs_integrated"),
        "quality_gates.yaml#technical.loudness_lufs_integrated",
    )
    target = _number(
        loudness.get("target"), "quality_gates.yaml#technical.loudness_lufs_integrated.target"
    )
    tolerance = _number(
        loudness.get("tolerance"), "quality_gates.yaml#technical.loudness_lufs_integrated.tolerance"
    )
    if target >= 0 or tolerance <= 0:
        raise ConfigError(
            "quality_gates.yaml loudness target must be negative with a positive tolerance"
        )
    true_peak = _number(
        technical.get("true_peak_dbtp_max"), "quality_gates.yaml#technical.true_peak_dbtp_max"
    )
    if true_peak >= 0:
        raise ConfigError("quality_gates.yaml#technical.true_peak_dbtp_max must be below 0 dBTP")

    content = _mapping(document.get("content"), "quality_gates.yaml#content")
    hook_seconds = _number(
        content.get("hook_within_seconds"), "quality_gates.yaml#content.hook_within_seconds"
    )
    if not 0 < hook_seconds <= 10:
        raise ConfigError("quality_gates.yaml#content.hook_within_seconds must be within (0, 10]")
    wer = _number(
        content.get("wer_spoken_vs_script_max"), "quality_gates.yaml#content.wer_spoken_vs_script_max"
    )
    if not 0 <= wer <= 1:
        raise ConfigError("quality_gates.yaml#content.wer_spoken_vs_script_max must be within [0, 1]")
    for flag in ("every_shot_needs_why", "every_effect_needs_why", "account_dna_check"):
        if content.get(flag) is not True:
            raise ConfigError(
                f"quality_gates.yaml#content.{flag} must stay true; "
                "no element check and no account check may be silently skipped"
            )

    severity = _mapping(document.get("severity"), "quality_gates.yaml#severity")
    for level in ("critical", "high", "medium", "low"):
        _text(severity.get(level), f"quality_gates.yaml#severity.{level}")

    approvals = _string_list(document.get("human_approvals"), "quality_gates.yaml#human_approvals")
    if "final_video" not in approvals:
        raise ConfigError("quality_gates.yaml#human_approvals must keep the final_video gate")

    return {
        "schema_version": version,
        "technical": {
            "resolution": resolution,
            "fps": 30,
            "channels": 2,
            "production_rate": 48000,
            "loudness_target_lufs": target,
            "loudness_tolerance_lu": tolerance,
            "true_peak_dbtp_max": true_peak,
        },
        "content": {
            "hook_within_seconds": hook_seconds,
            "wer_spoken_vs_script_max": wer,
            "every_shot_needs_why": True,
            "every_effect_needs_why": True,
            "account_dna_check": True,
        },
        "severity": {level: severity[level] for level in ("critical", "high", "medium", "low")},
        "human_approvals": approvals,
    }


def _require_fields(account_id: str, account: dict[str, Any], fields: tuple[str, ...]) -> None:
    missing = [field for field in fields if field not in account]
    if missing:
        raise ConfigError(f"{account_id} is missing required fields: {', '.join(missing)}")


def validate_configuration(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Validate account separation and cross-file references before any generation."""
    root = find_config_dir(config_dir)
    found = list_accounts(root)
    if set(found) != set(ACCOUNT_FILES):
        raise ConfigError(f"Expected both account files, found: {found}")

    accounts = {account_id: load_account(account_id, root) for account_id in ACCOUNT_FILES}
    common = ("id", "name", "language", "voice", "music", "length", "cross_account_forbidden")
    for account_id, account in accounts.items():
        _require_fields(account_id, account, common)
        forbidden = account.get("cross_account_forbidden")
        if not isinstance(forbidden, list) or not forbidden:
            raise ConfigError(f"{account_id} must declare non-empty cross_account_forbidden rules")
        if account.get("language", {}).get("voice") != "en":
            raise ConfigError(f"{account_id} violates the DNA English-voice rule")
        load_cross_account_terms(account_id, root)

    psych = accounts["account_01_psychology"]
    story = accounts["account_02_storytelling"]
    _require_fields(
        "account_01_psychology",
        psych,
        ("core_promise", "content_pillars", "script_structure", "hook_families", "visual"),
    )
    _require_fields(
        "account_02_storytelling",
        story,
        ("identity_line", "story_pillars", "story_progression", "bibles", "continuity_gate", "visual"),
    )
    if story.get("visual", {}).get("ai_first") is not True:
        raise ConfigError("Account 02 must remain AI-first according to the DNA")
    if "character_bible_fields" in psych.get("bibles", {}):
        raise ConfigError("Account 01 must not import Account 02 character-bible identity")
    if psych.get("name") == story.get("name"):
        raise ConfigError("The two accounts must have distinct names")

    voices = load_voices_config(root)
    for account_id, account in accounts.items():
        ref = str(account.get("voice", {}).get("profile_ref", ""))
        expected = f"voices.yaml#{VOICE_ACCOUNT_KEYS[account_id]}"
        if ref != expected:
            raise ConfigError(f"{account_id} must reference {expected}, got {ref!r}")

    quality = load_quality_gates_config(root)
    models = load_models_config(root)
    reactor = load_reactor_config(root)
    references = load_references_config(root)
    technical = quality["technical"]

    return {
        "ok": True,
        "config_dir": str(root),
        "schema_versions": {
            "models": models["schema_version"],
            "voices": voices["schema_version"],
            "quality_gates": quality["schema_version"],
            "reactor": reactor["schema_version"],
            "references": references["schema_version"],
        },
        "references": {"default_model": references["cloudflare"]["default_model"]},
        "reactor": {
            "default_model": reactor["default_model"],
            "cost_per_minute_usd": reactor["models"][reactor["default_model"]][
                "cost_per_minute_usd"
            ],
            "max_usd_per_shot": reactor["budget"]["max_usd_per_shot"],
            "max_usd_per_run": reactor["budget"]["max_usd_per_run"],
        },
        "accounts": {
            account_id: {
                "name": account["name"],
                "voice_language": account["language"]["voice"],
                "cross_forbidden_rules": len(account["cross_account_forbidden"]),
            }
            for account_id, account in accounts.items()
        },
        "technical_master": {"resolution": technical["resolution"], "fps": technical["fps"]},
        "writer_model": models["selected"]["writer"],
    }


REFERENCE_MODES = ("none", "image_b64")


def load_reactor_config(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load the Reactor economy policy: cheapest model first, one session per shot.

    The guard rails here are the money guard: a default model that is one of the
    cheapest, a single-session token, and a hard per-session second cap. Reactor
    bills per GPU-second, so a policy that could hold a session open is refused.
    """
    root = find_config_dir(config_dir)
    path = root / "reactor.yaml"
    document = load_yaml(path)
    version = _check_schema_version(path, document)

    api = _mapping(document.get("api"), "reactor.yaml#api")
    base_url = _text(api.get("base_url"), "reactor.yaml#api.base_url").rstrip("/")
    tokens_path = _text(api.get("tokens_path"), "reactor.yaml#api.tokens_path")
    sessions_path = _text(api.get("sessions_path"), "reactor.yaml#api.sessions_path")
    api_version = str(api.get("api_version") or "")

    video = _mapping(document.get("video"), "reactor.yaml#video")
    economy = _mapping(video.get("economy"), "reactor.yaml#video.economy")
    if not economy:
        raise ConfigError("reactor.yaml#video.economy must list at least one model")

    models: dict[str, dict[str, Any]] = {}
    for slug, raw in economy.items():
        label = f"reactor.yaml#video.economy.{slug}"
        if not isinstance(slug, str) or "/" not in slug:
            raise ConfigError(f"{label}: a model slug must look like owner/name")
        entry = _mapping(raw, label)
        cost = _number(entry.get("cost_per_minute_usd"), f"{label}.cost_per_minute_usd")
        if cost <= 0:
            raise ConfigError(f"{label}.cost_per_minute_usd must be positive")
        references = entry.get("references", "none")
        if references not in REFERENCE_MODES:
            raise ConfigError(f"{label}.references must be one of {', '.join(REFERENCE_MODES)}")
        max_references = entry.get("max_references", 0 if references == "none" else 1)
        if isinstance(max_references, bool) or not isinstance(max_references, int) or max_references < 0:
            raise ConfigError(f"{label}.max_references must be a non-negative integer")
        if references == "none" and max_references != 0:
            raise ConfigError(f"{label}.max_references must be 0 when references is 'none'")
        if references != "none" and max_references < 1:
            raise ConfigError(f"{label}.max_references must be at least 1 when it accepts images")
        models[slug] = {
            "cost_per_minute_usd": cost,
            "references": references,
            "max_references": max_references,
            "prompt_command": _text(entry.get("prompt_command"), f"{label}.prompt_command"),
            "start_command": _text(entry.get("start_command"), f"{label}.start_command"),
        }

    default_model = _text(video.get("default_model"), "reactor.yaml#video.default_model")
    if default_model not in models:
        raise ConfigError(
            f"reactor.yaml#video.default_model {default_model!r} is not in video.economy"
        )
    cheapest = min(entry["cost_per_minute_usd"] for entry in models.values())
    if models[default_model]["cost_per_minute_usd"] > cheapest:
        raise ConfigError(
            f"reactor.yaml#video.default_model {default_model!r} costs more than the cheapest "
            "hosted model; the default must stay on the cheapest tier"
        )

    reference_model = _text(video.get("reference_model"), "reactor.yaml#video.reference_model")
    if reference_model not in models:
        raise ConfigError(
            f"reactor.yaml#video.reference_model {reference_model!r} is not in video.economy"
        )
    if models[reference_model]["references"] == "none":
        raise ConfigError(
            f"reactor.yaml#video.reference_model {reference_model!r} cannot accept reference images"
        )

    session = _mapping(document.get("session"), "reactor.yaml#session")
    max_sessions = session.get("max_sessions_per_token")
    if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions != 1:
        raise ConfigError(
            "reactor.yaml#session.max_sessions_per_token must stay 1: one token, one shot, "
            "so no cached session can keep a GPU billing"
        )
    max_session_seconds = _number(
        session.get("max_session_seconds"), "reactor.yaml#session.max_session_seconds"
    )
    if not 0 < max_session_seconds <= 300:
        raise ConfigError("reactor.yaml#session.max_session_seconds must be within (0, 300]")
    token_lifetime = _number(
        session.get("token_lifetime_seconds"), "reactor.yaml#session.token_lifetime_seconds"
    )
    if token_lifetime < max_session_seconds:
        raise ConfigError(
            "reactor.yaml#session.token_lifetime_seconds must outlast max_session_seconds"
        )
    close_reason = _text(session.get("close_reason"), "reactor.yaml#session.close_reason")
    if len(close_reason.encode("utf-8")) > 256:
        raise ConfigError("reactor.yaml#session.close_reason must fit the 256-byte API limit")

    budget = _mapping(document.get("budget"), "reactor.yaml#budget")
    max_usd = _number(budget.get("max_usd_per_shot"), "reactor.yaml#budget.max_usd_per_shot")
    if max_usd <= 0:
        raise ConfigError("reactor.yaml#budget.max_usd_per_shot must be positive")
    max_usd_run = _number(
        budget.get("max_usd_per_run", max_usd * 3), "reactor.yaml#budget.max_usd_per_run"
    )
    if max_usd_run < max_usd:
        raise ConfigError(
            "reactor.yaml#budget.max_usd_per_run must be at least max_usd_per_shot; "
            "a run ceiling below one shot can never allow a shot"
        )

    return {
        "schema_version": version,
        "api": {
            "base_url": base_url,
            "tokens_path": tokens_path,
            "sessions_path": sessions_path,
            "api_version": api_version,
        },
        "models": models,
        "default_model": default_model,
        "reference_model": reference_model,
        "session": {
            "max_sessions_per_token": max_sessions,
            "max_session_seconds": max_session_seconds,
            "token_lifetime_seconds": token_lifetime,
            "close_reason": close_reason,
        },
        "budget": {"max_usd_per_shot": max_usd, "max_usd_per_run": max_usd_run},
    }


CLOUDFLARE_MODEL_PREFIX = "@cf/"
CLOUDFLARE_TRANSPORTS = ("json", "multipart")


def load_references_config(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load the live reference-image policy: Cloudflare model list and env names.

    Keys are never read here: the provider resolves them from the environment at
    call time, so a config file can be copied around without carrying secrets.
    """
    root = find_config_dir(config_dir)
    path = root / "references.yaml"
    document = load_yaml(path)
    version = _check_schema_version(path, document)

    cloudflare = _mapping(document.get("cloudflare"), "references.yaml#cloudflare")
    base_url = _text(cloudflare.get("base_url"), "references.yaml#cloudflare.base_url").rstrip("/")
    account_env = _text(cloudflare.get("account_env"), "references.yaml#cloudflare.account_env")
    token_env = _text(cloudflare.get("token_env"), "references.yaml#cloudflare.token_env")

    raw_models = _mapping(cloudflare.get("models"), "references.yaml#cloudflare.models")
    if not raw_models:
        raise ConfigError("references.yaml#cloudflare.models must list at least one model")
    models: dict[str, dict[str, Any]] = {}
    for slug, raw in raw_models.items():
        label = f"references.yaml#cloudflare.models.{slug}"
        if not isinstance(slug, str) or not slug.startswith(CLOUDFLARE_MODEL_PREFIX):
            raise ConfigError(f"{label}: a Cloudflare model id must start with {CLOUDFLARE_MODEL_PREFIX}")
        entry = _mapping(raw or {}, label)
        transport = entry.get("transport", "json")
        if transport not in CLOUDFLARE_TRANSPORTS:
            raise ConfigError(
                f"{label}.transport must be one of {', '.join(CLOUDFLARE_TRANSPORTS)}"
            )
        steps = entry.get("steps")
        if steps is not None and (
            isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 8
        ):
            raise ConfigError(f"{label}.steps must be an integer within 1..8, or null")
        if transport == "multipart" and steps is not None:
            raise ConfigError(
                f"{label}.steps must stay null: the FLUX.2 klein models fix steps at 4 "
                "and do not accept it in the multipart body"
            )
        dimensions: dict[str, int | None] = {}
        for field in ("width", "height"):
            value = entry.get(field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096
            ):
                raise ConfigError(f"{label}.{field} must be an integer within 1..4096, or null")
            dimensions[field] = value
        models[slug] = {"transport": transport, "steps": steps, **dimensions}

    default_model = _text(cloudflare.get("default_model"), "references.yaml#cloudflare.default_model")
    if default_model not in models:
        raise ConfigError(
            f"references.yaml#cloudflare.default_model {default_model!r} is not in the model list"
        )
    timeout = _number(
        cloudflare.get("timeout_seconds"), "references.yaml#cloudflare.timeout_seconds"
    )
    if not 0 < timeout <= 600:
        raise ConfigError("references.yaml#cloudflare.timeout_seconds must be within (0, 600]")

    return {
        "schema_version": version,
        "cloudflare": {
            "base_url": base_url,
            "account_env": account_env,
            "token_env": token_env,
            "default_model": default_model,
            "models": models,
            "timeout_seconds": timeout,
        },
    }
