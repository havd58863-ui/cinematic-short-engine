"""The account identity and writing rules that every writing prompt must carry."""

from __future__ import annotations

import pathlib

import yaml

from engine.config import ConfigError, find_config_dir, load_yaml
from engine.contracts import AccountId

RULES_PATH = pathlib.Path("scriptwriter") / "rules.md"
# Writing-relevant identity only. `cross_account_terms` stays out on purpose:
# listing the other account's words in the prompt invites the model to echo them.
IDENTITY_KEYS = (
    "core_promise",
    "identity_line",
    "audience",
    "contract",
    "emotional_engines",
    "emotional_core",
    "content_pillars",
    "story_pillars",
    "hook_families",
    "opening_patterns",
    "script_structure",
    "story_progression",
    "writing_rules",
    "visual",
    "voice",
    "cross_account_forbidden",
)


def load_guidance(account: AccountId, config_dir: str | pathlib.Path | None = None) -> str:
    """Return the prompt block for one account; a missing source stops the run."""
    directory = find_config_dir(config_dir)
    rules = directory / RULES_PATH
    if not rules.is_file():
        raise ConfigError(f"writing rules are missing: {rules}")
    profile = load_yaml(directory / "accounts" / f"{account.value}.yaml")
    identity = {key: profile[key] for key in IDENTITY_KEYS if key in profile}
    return "\n".join(
        [
            rules.read_text(encoding="utf-8").strip(),
            "",
            f"# Identity of {account.value} (the only identity you may use)",
            yaml.safe_dump(identity, sort_keys=False, allow_unicode=True).strip(),
        ]
    )
