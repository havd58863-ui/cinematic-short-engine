"""The writer carries the account identity, and the 503 chain reaches Flash."""

from __future__ import annotations

import json
import re

import pytest

from engine.brain.gemini import MODEL_CHAIN, THINKING_LEVELS, GeminiClient
from engine.brain.guidance import load_guidance
from engine.brain.transport import TransportError
from engine.config import find_config_dir, load_yaml
from engine.contracts import AccountId

STORY_FORMS = (
    "mystery_reveal",
    "memory_nostalgia",
    "wonder_discovery",
    "quest_adventure",
    "relationship_bond",
    "quiet_accumulation",
    "folktale_cycle",
    "homecoming_belonging",
)
STORY_SECTION = "# Narrative forms for this account"
GENERAL_RULES = (
    "The voice names what the image cannot",
    "Vary sentence length for the ear",
    "Change the structure, not the nouns",
)


@pytest.mark.parametrize("account", list(AccountId))
def test_guidance_carries_the_rules_and_one_identity(account: AccountId) -> None:
    text = load_guidance(account)
    other = next(a for a in AccountId if a is not account)
    assert "Re-hook at 5-7 seconds" in text
    assert account.value in text
    assert other.value not in text
    assert "cross_account_terms" not in text


class _Unavailable:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.payloads: list[dict] = []

    def post_json(self, url, payload, **_):
        self.payloads.append(payload)
        if len(self.payloads) <= self.failures:
            raise TransportError("HTTP 503 Service Unavailable", status=503)
        return {"candidates": [{"content": {"parts": [{"text": json.dumps({"ok": True})}]}}]}


def test_four_unavailable_models_reach_the_last_one() -> None:
    transport = _Unavailable(failures=4)
    client = GeminiClient(
        transport=transport,
        environ={"GEMINI_API_KEY": "k"},
        backoff_seconds=0,
        sleep=lambda seconds: None,
    )
    reply = client.generate_json("write")
    assert reply.model == MODEL_CHAIN[-1]
    assert reply.attempts == 5
    levels = [p["generationConfig"]["thinkingConfig"]["thinkingLevel"] for p in transport.payloads]
    assert levels == [THINKING_LEVELS[model] for model in MODEL_CHAIN]
    assert levels == ["minimal", "minimal", "low", "medium", "low"]


def _story_section() -> str:
    text = load_guidance(AccountId.STORYTELLING)
    start = text.index(STORY_SECTION)
    return text[start:]


def test_the_narrative_forms_reach_the_storytelling_prompt_only() -> None:
    story = load_guidance(AccountId.STORYTELLING)
    psychology = load_guidance(AccountId.PSYCHOLOGY)

    assert "Identity is a compass, not a plot template" in story
    for form in STORY_FORMS:
        assert form in story
        assert form not in psychology
    assert STORY_SECTION not in psychology
    assert "Fair mystery" in story and "Fair mystery" not in psychology


def test_the_forms_reference_is_complete_and_one_line_each() -> None:
    raw = load_yaml(find_config_dir() / "scriptwriter" / "storytelling_forms.yaml")

    assert tuple(raw["forms"]) == STORY_FORMS
    for name, form in raw["forms"].items():
        assert set(form) == {"engine", "shape", "ending"}, name
        assert all(str(value).strip() for value in form.values()), name
    assert len(raw["craft_rules"]) == 4
    assert len(raw["repetition_rules"]) == 4
    # The prompt carries one line per form, so the reference cannot quietly grow into a manual.
    section = _story_section()
    for form in STORY_FORMS:
        assert section.count(f"- {form}:") == 1


def test_the_craft_reference_never_mentions_an_audience_category() -> None:
    raw = (find_config_dir() / "scriptwriter" / "storytelling_forms.yaml").read_text(encoding="utf-8")
    banned = re.compile(
        r"\bchildren\b|\bchild\b|\bkids?\b|\bteen(ager)?s?\b|\bpicture book\b"
        r"|\bpage plan\b|\bage\b|\bgrade\b",
        re.IGNORECASE,
    )
    assert banned.findall(raw) == []


@pytest.mark.parametrize("account", list(AccountId))
def test_the_three_general_rules_reach_both_accounts(account: AccountId) -> None:
    text = load_guidance(account)

    for rule in GENERAL_RULES:
        assert rule in text
    assert text.count("Change the structure, not the nouns") == 1
