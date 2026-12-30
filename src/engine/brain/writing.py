"""Bounded write -> validate -> repair loop.

`validate_script` and `detect_cross_account_leaks` decide when a draft is
acceptable. When they refuse it, their exact issues become the repair
instructions for the next attempt. After the bounded budget the loop raises
`WritingFailed`, unless the only remaining issues are soft length warnings and
the draft is inside the hard safety range: then it accepts the cleanest draft
and records those warnings instead of killing the run.
"""

from __future__ import annotations

import pathlib
import time
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from engine.brain.guidance import load_guidance
from engine.contracts import AccountId, StrictModel
from engine.validation import (
    SOFT_LENGTH_CODES,
    CrossAccountLeak,
    ScriptConstraints,
    ValidationReport,
    detect_cross_account_leaks,
    load_account_leaks,
    load_script_constraints,
    validate_script,
)


class WritingFailed(RuntimeError):
    def __init__(self, message: str, *, attempts: int, issues: Sequence[str]) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.issues = list(issues)


class ScriptDraft(StrictModel):
    account: AccountId
    script: dict[str, Any]
    attempts: int = Field(ge=1)
    elapsed_seconds: float = Field(ge=0)
    length_warnings: list[str] = Field(default_factory=list)


def build_writing_prompt(
    *,
    account: AccountId,
    constraints: ScriptConstraints,
    brief: str,
    issues: Sequence[str] = (),
    guidance: str = "",
) -> str:
    low, high = constraints.total_words
    lines = [
        f"Write one short-form script for the {account.value} account.",
        "Return exactly one JSON object and nothing else.",
        f"Required fields: {', '.join(constraints.required_fields)}.",
        f"Spoken fields: {', '.join(constraints.spoken_fields)}; total spoken words {low}-{high}.",
    ]
    for field, budget in constraints.beat_budgets.items():
        lines.append(f"- {field}: {budget.min_words}-{budget.max_words} words")
    if constraints.hook_field and constraints.hook_max_words:
        lines.append(
            f"- {constraints.hook_field} must read in under {constraints.hook_max_words} words"
        )
    if guidance:
        lines.append(guidance)
    lines.append(f"Brief: {brief.strip()}")
    if issues:
        lines.append("Your previous answer was rejected. Fix every item and return the full object:")
        lines.extend(f"- {issue}" for issue in issues)
    return "\n".join(lines)


def script_text(value: Any) -> str:
    """All readable strings of a script object, so the DNA scan cannot miss a field."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(script_text(item) for item in value.values())
    if isinstance(value, Sequence):
        return " ".join(script_text(item) for item in value)
    return ""


def _issue_strings(report, leaks: Sequence[CrossAccountLeak]) -> list[str]:
    strings = [
        f"{issue.code.value} {issue.field or '-'}: expected {issue.expected}, "
        f"actual {issue.actual} ({issue.repair_hint})"
        for issue in report.issues
    ]
    strings.extend(f"CROSS_ACCOUNT_TERM {leak.term}: {leak.rule}" for leak in leaks)
    return list(dict.fromkeys(strings))


def _distance_from_range(report: ValidationReport, constraints: ScriptConstraints) -> int:
    """How far the spoken total sits outside the soft range; 0 when inside it."""
    total = int(report.metrics.get("spoken_words", 0))
    low, high = constraints.total_words
    if total < low:
        return low - total
    if total > high:
        return total - high
    return 0


class ScriptWriter:
    def __init__(
        self,
        client,
        *,
        account: AccountId | str,
        config_dir: str | pathlib.Path | None = None,
        repair_attempts: int = 2,
    ) -> None:
        if repair_attempts < 0:
            raise ValueError("repair_attempts cannot be negative")
        self._client = client
        self._account = AccountId(str(account))
        self._config_dir = config_dir
        self._constraints = load_script_constraints(self._account, config_dir=config_dir)
        self._leaks = load_account_leaks(self._account, config_dir)
        self._guidance = load_guidance(self._account, config_dir)
        self._repair_attempts = repair_attempts

    @property
    def max_attempts(self) -> int:
        return 1 + self._repair_attempts

    def write(self, brief: str) -> ScriptDraft:
        started = time.monotonic()
        issues: list[str] = []
        best: tuple[tuple[int, int], dict[str, Any], list[str]] | None = None
        for attempt in range(1, self.max_attempts + 1):
            prompt = build_writing_prompt(
                account=self._account,
                constraints=self._constraints,
                brief=brief,
                issues=issues,
                guidance=self._guidance,
            )
            script = self._client.generate_json(prompt).payload
            report = validate_script(script, self._constraints, forbidden_terms=self._leaks)
            leaks = detect_cross_account_leaks(script_text(script), self._account, self._config_dir)
            issues = _issue_strings(report, leaks)
            if not issues:
                return ScriptDraft(
                    account=self._account,
                    script=script,
                    attempts=attempt,
                    elapsed_seconds=round(time.monotonic() - started, 3),
                )
            if not leaks and all(issue.code in SOFT_LENGTH_CODES for issue in report.issues):
                score = (len(report.issues), _distance_from_range(report, self._constraints))
                if best is None or score < best[0]:
                    best = (score, script, issues)
        if best is not None:
            _, script, warnings = best
            return ScriptDraft(
                account=self._account,
                script=script,
                attempts=self.max_attempts,
                elapsed_seconds=round(time.monotonic() - started, 3),
                length_warnings=warnings,
            )
        raise WritingFailed(
            f"{self._account.value} script failed validation after {self.max_attempts} attempts: "
            + "; ".join(issues),
            attempts=self.max_attempts,
            issues=issues,
        )
