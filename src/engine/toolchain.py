"""Toolchain manifest loading and privacy-safe local diagnostics."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import platform
import shutil
import sys
from typing import Any

from engine.config import ConfigError, find_config_dir, load_yaml

# The six keys a live run needs, and only these: doctor reports presence, never values.
SECRET_ENV_NAMES = (
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_TOKEN",
    "GEMINI_API_KEY",
    "REACTOR_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)


def load_toolchain(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    return load_yaml(find_config_dir(config_dir) / "toolchain.yaml")


def _repo_root(config_dir: pathlib.Path) -> pathlib.Path:
    return config_dir.parent


def validate_toolchain_manifest(config_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    root = find_config_dir(config_dir)
    manifest = load_yaml(root / "toolchain.yaml")
    allowed_statuses = set(manifest.get("status_values", []))
    tools = manifest.get("tools")
    if not isinstance(tools, list) or not tools:
        raise ConfigError("toolchain.yaml must contain a non-empty tools list")

    seen: set[str] = set()
    errors: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict):
            errors.append("Every tool entry must be a mapping")
            continue
        tool_id = str(tool.get("id", ""))
        if not tool_id:
            errors.append("A tool entry is missing id")
            continue
        if tool_id in seen:
            errors.append(f"Duplicate tool id: {tool_id}")
        seen.add(tool_id)

        status = tool.get("verification", {}).get("status")
        if status not in allowed_statuses:
            errors.append(f"{tool_id} has unknown verification status {status!r}")

        install = tool.get("install", {})
        lock = install.get("lock") if isinstance(install, dict) else None
        if install.get("mode") == "python_lock" and lock:
            if not (_repo_root(root) / str(lock)).is_file():
                errors.append(f"{tool_id} references a missing lock file: {lock}")

    if errors:
        raise ConfigError("; ".join(errors))

    profiles = manifest.get("image_profiles")
    if not isinstance(profiles, dict) or not isinstance(profiles.get("base"), list):
        raise ConfigError("toolchain.yaml must declare image_profiles with a base list")
    for profile_name, tool_ids in profiles.items():
        if not isinstance(tool_ids, list):
            raise ConfigError(f"image_profiles.{profile_name} must be a list of tool ids")
        unknown = [str(tool_id) for tool_id in tool_ids if str(tool_id) not in seen]
        if unknown:
            raise ConfigError(
                f"image_profiles.{profile_name} references unknown tools: {', '.join(unknown)}"
            )

    return {
        "ok": True,
        "tool_count": len(tools),
        "tool_ids": sorted(seen),
        "image_profiles": sorted(str(name) for name in profiles),
    }


def required_tools(manifest: dict[str, Any], profile: str) -> list[dict[str, Any]]:
    """Resolve the tools an image profile must provide (base tools plus profile extras)."""
    profiles = manifest.get("image_profiles")
    if not isinstance(profiles, dict):
        raise ConfigError("toolchain.yaml must declare image_profiles")
    base = profiles.get("base")
    if not isinstance(base, list):
        raise ConfigError("toolchain.yaml must declare image_profiles.base")
    if profile != "base" and profile not in profiles:
        valid = ", ".join(sorted(str(name) for name in profiles))
        raise ConfigError(f"Unknown image profile '{profile}'. Valid profiles: {valid}")
    extra = [] if profile == "base" else profiles[profile]
    if not isinstance(extra, list):
        raise ConfigError(f"image_profiles.{profile} must be a list of tool ids")

    wanted = list(dict.fromkeys([*base, *extra]))
    by_id = {
        str(tool.get("id")): tool
        for tool in manifest.get("tools", [])
        if isinstance(tool, dict)
    }
    unknown = [str(tool_id) for tool_id in wanted if str(tool_id) not in by_id]
    if unknown:
        raise ConfigError(f"image profile '{profile}' references unknown tools: {', '.join(unknown)}")
    return [by_id[str(tool_id)] for tool_id in wanted]


def _module_present(name: str) -> bool:
    """Presence check that never raises (dotted names import their parent package)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def diagnose(
    config_dir: str | pathlib.Path | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Report installed local capabilities without importing heavy packages or exposing secrets."""
    manifest = load_toolchain(config_dir)
    modules: dict[str, bool] = {}
    binaries: dict[str, str | None] = {}

    for tool in manifest.get("tools", []):
        for module in tool.get("python_modules") or []:
            modules[str(module)] = _module_present(str(module))
        for binary in tool.get("binaries") or []:
            binaries[str(binary)] = shutil.which(str(binary))

    result: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "required_major_minor": manifest.get("python", {}).get("required"),
            "ok": sys.version_info[:2] == (3, 12),
            "executable": sys.executable,
        },
        "modules": modules,
        "binaries": binaries,
        "secrets_present": {name: bool(os.getenv(name)) for name in SECRET_ENV_NAMES},
        "notes": [
            "Secrets are reported as present/absent only; values are never printed.",
            "Module presence is checked without importing heavy ML libraries.",
            "Live Gemini, Reactor and Cloudflare checks need the owner's keys and are separate smoke gates.",
        ],
    }

    if profile is not None:
        tools = required_tools(manifest, profile)
        required_modules = sorted(
            {str(m) for tool in tools for m in (tool.get("python_modules") or [])}
        )
        required_binaries = sorted({str(b) for tool in tools for b in (tool.get("binaries") or [])})
        missing_modules = [m for m in required_modules if not modules.get(m, _module_present(m))]
        missing_binaries = [b for b in required_binaries if not binaries.get(b)]
        result["strict"] = {
            "profile": profile,
            "required_tools": [str(tool.get("id")) for tool in tools],
            "required_modules": required_modules,
            "required_binaries": required_binaries,
            "missing_modules": missing_modules,
            "missing_binaries": missing_binaries,
            "ok": not missing_modules and not missing_binaries,
        }

    return result
