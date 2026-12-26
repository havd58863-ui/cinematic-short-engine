#!/usr/bin/env python3
"""Check a script JSON with the repository's own gates plus the skill's hook rules."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from engine.brain.writing import script_text  # noqa: E402
from engine.contracts import AccountId  # noqa: E402
from engine.validation import (  # noqa: E402
    ScriptConstraints,
    detect_cross_account_leaks,
    load_account_leaks,
    load_script_constraints,
    validate_script,
)

SHORT_PROFILES = {"test": (12, 20), "short": (70, 150)}
GREETINGS = ("hey guys", "welcome back", "hi everyone", "hello everyone")
EXTRA_KEYS = ("account", "on_screen_text", "visual_prompts", "self_review")


def constraints_for(account: AccountId, profile: str) -> ScriptConstraints:
    if profile == "engine":
        return load_script_constraints(account, config_dir=ROOT / "config")
    fields = ["hook", "body", "closing"]
    return ScriptConstraints(
        account=account,
        spoken_fields=fields,
        required_fields=fields,
        total_words=SHORT_PROFILES[profile],
        hook_field="hook",
        hook_max_words=11,
    )


def check(script: dict, account: AccountId, profile: str) -> list[str]:
    spec = constraints_for(account, profile)
    config = ROOT / "config"
    report = validate_script(script, spec, forbidden_terms=load_account_leaks(account, config))
    issues = [f"{i.code.value} {i.field or '-'}: {i.expected}; got {i.actual}" for i in report.issues]
    issues += [
        f"CROSS_ACCOUNT_TERM {leak.term}"
        for leak in detect_cross_account_leaks(script_text(script), account, config)
    ]
    issues += [f"MISSING_SKILL_KEY {key}" for key in EXTRA_KEYS if not script.get(key)]
    first = str(script.get(spec.spoken_fields[0], ""))
    first_sentence = re.split(r"(?<=[.!?])\s+", first.strip())[0]
    if len(first_sentence.split()) > 11:
        issues.append("FIRST_SENTENCE_TOO_LONG: at most 11 words")
    spoken = " ".join(str(script.get(field, "")) for field in spec.spoken_fields)
    issues += [f"GREETING {g}" for g in GREETINGS if g in spoken.lower()]
    if re.search(r"[\[\]()]", spoken):
        issues.append("STAGE_DIRECTION: brackets in spoken text")
    return list(dict.fromkeys(issues))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=pathlib.Path)
    parser.add_argument("--account", required=True, choices=[a.value for a in AccountId])
    parser.add_argument("--profile", default="engine", choices=["engine", *SHORT_PROFILES])
    args = parser.parse_args()
    script = json.loads(args.script.read_text(encoding="utf-8"))
    if not isinstance(script, dict):
        print("SCHEMA_INVALID: expected one JSON object")
        return 1
    account = AccountId(args.account)
    total = 0
    for field in constraints_for(account, args.profile).spoken_fields:
        count = len(str(script.get(field, "")).split())
        total += count
        print(f"{field}: {count} words, ~{count / 2.5:.1f}s")
    print(f"total: {total} words, ~{total / 2.5:.1f}s")
    issues = check(script, account, args.profile)
    print("\n".join(issues) if issues else "PASS")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
