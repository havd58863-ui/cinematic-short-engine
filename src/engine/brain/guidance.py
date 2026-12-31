"""The account identity and writing rules that every writing prompt must carry."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping

import yaml

from engine.config import ConfigError, find_config_dir, load_yaml
from engine.contracts import AccountId

RULES_PATH = pathlib.Path("scriptwriter") / "rules.md"
# Editorial craft for one account only: the psychology writer must never see a form.
STORY_FORMS_PATH = pathlib.Path("scriptwriter") / "storytelling_forms.yaml"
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


def _storytelling_craft(directory: pathlib.Path) -> str:
    """The narrative forms and craft rules, rendered compactly for the storytelling prompt."""
    path = directory / STORY_FORMS_PATH
    if not path.is_file():
        raise ConfigError(f"the storytelling craft reference is missing: {path}")
    raw = load_yaml(path)
    forms = raw.get("forms")
    if not isinstance(forms, Mapping) or not forms:
        raise ConfigError("storytelling_forms.yaml must declare at least one narrative form")
    tone = raw.get("literary_tone")
    if not isinstance(tone, str) or not tone.strip():
        raise ConfigError("storytelling_forms.yaml must declare literary_tone")
    clarity = raw.get("clarity_and_anti_cliche")
    if not isinstance(clarity, list) or not clarity:
        raise ConfigError("storytelling_forms.yaml must declare clarity_and_anti_cliche rules")
    if not all(isinstance(rule, str) and rule.strip() for rule in clarity):
        raise ConfigError("storytelling_forms.yaml clarity_and_anti_cliche rules must be text")
    lines = [
        "# Literary tone",
        tone.strip(),
        "",
        "# Clarity and anti-cliché",
    ]
    lines.extend(f"- {rule.strip()}" for rule in clarity)
    lines.extend(
        [
            "",
            "# Narrative forms for this account (choose exactly one primary form that fits the idea)",
            str(raw.get("principle", "")).strip(),
        ]
    )
    for name, form in forms.items():
        lines.append(
            f"- {name}: engine {form['engine']}; shape {form['shape']}; ending {form['ending']}"
        )
    lines.append("# Craft rules")
    lines.extend(f"- {rule}" for rule in raw.get("craft_rules", []))
    lines.append("# Anti-repetition")
    lines.extend(f"- {rule}" for rule in raw.get("repetition_rules", []))
    return "\n".join(line for line in lines if line.strip())


def load_guidance(account: AccountId, config_dir: str | pathlib.Path | None = None) -> str:
    """Return the prompt block for one account; a missing source stops the run."""
    directory = find_config_dir(config_dir)
    rules = directory / RULES_PATH
    if not rules.is_file():
        raise ConfigError(f"writing rules are missing: {rules}")
    profile = load_yaml(directory / "accounts" / f"{account.value}.yaml")
    identity = {key: profile[key] for key in IDENTITY_KEYS if key in profile}
    blocks = [
        rules.read_text(encoding="utf-8").strip(),
        "",
        f"# Identity of {account.value} (the only identity you may use)",
        yaml.safe_dump(identity, sort_keys=False, allow_unicode=True).strip(),
    ]
    if account is AccountId.STORYTELLING:
        blocks += ["", _storytelling_craft(directory)]
    return "\n".join(blocks)
