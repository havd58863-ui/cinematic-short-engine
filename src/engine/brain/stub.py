"""Deterministic local writer: a valid script with no model server.

The offline pipeline and the tests use it. It fills the spoken beats from the
budgets locked in `writing_gate.yaml`, so validation passes for the right
reasons — word counts, beat budgets and DNA separation are still enforced —
instead of being bypassed.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from engine.brain.reply import ScriptReply
from engine.contracts import AccountId
from engine.validation import load_script_constraints

_FIXED_FIELDS = {
    "title": "The Local Slice",
    "hook_family": "recognition",
    "visual_metaphor": "A phone glowing face-up in an empty room at night.",
    "world": "A quiet northern town under low grey light.",
    "hero_shot": "A lone figure waiting at a rain-bright window.",
}


class StubScriptClient:
    """Same surface as `OllamaClient.generate_json`, without a network."""

    def __init__(
        self, *, account: AccountId | str = AccountId.PSYCHOLOGY, config_dir: str | pathlib.Path | None = None
    ) -> None:
        self._account = AccountId(str(account))
        self._constraints = load_script_constraints(self._account, config_dir=config_dir)
        self.model = "stub"
        self.calls: list[str] = []

    @property
    def constraints(self):
        return self._constraints

    @staticmethod
    def _filler(field: str, count: int) -> str:
        prefix = "".join(character for character in field if character.isalpha())[:2] or "xx"
        return " ".join(f"{prefix}{index}" for index in range(count)) + "."

    def _counts(self) -> dict[str, int]:
        """Beat counts that reach the total floor, since per-beat floors no longer sum to it."""
        budgets = {
            field: budget
            for field in self._constraints.spoken_fields
            if (budget := self._constraints.beat_budgets.get(field)) is not None
        }
        counts = {field: budget.min_words for field, budget in budgets.items()}
        target = self._constraints.total_words[0]
        total = sum(counts.values())
        while total < target:
            grew = False
            for field, budget in budgets.items():
                if total >= target:
                    break
                if counts[field] < budget.max_words:
                    counts[field] += 1
                    total += 1
                    grew = True
            if not grew:
                break
        return counts

    def script(self) -> dict[str, Any]:
        script: dict[str, Any] = {"account": self._account.value}
        counts = self._counts()
        for field in self._constraints.required_fields:
            budget = self._constraints.beat_budgets.get(field)
            if budget is not None:
                script[field] = self._filler(field, counts.get(field, budget.min_words))
            else:
                script[field] = _FIXED_FIELDS.get(
                    field, f"{field.replace('_', ' ').capitalize()} placeholder for the local run."
                )
        return script

    def generate_json(self, prompt: str, *, seed: int = 0) -> ScriptReply:
        self.calls.append(prompt)
        return ScriptReply(model=self.model, payload=self.script(), attempts=1)


class PreparedScriptClient:
    """Replays a script JSON written ahead of time, with no model server at all.

    The reply still goes through `ScriptWriter`, so a prepared script passes the same
    validation and cross-account leak gates as a written one.
    """

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self.model = "prepared"
        self.calls: list[str] = []

    def generate_json(self, prompt: str, *, seed: int = 0) -> ScriptReply:
        self.calls.append(prompt)
        return ScriptReply(
            model=self.model,
            payload=json.loads(self.path.read_text(encoding="utf-8")),
            attempts=1,
        )
