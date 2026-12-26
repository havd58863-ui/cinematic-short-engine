"""The writer carries the account identity, and the 503 chain reaches Flash."""

from __future__ import annotations

import json

import pytest

from engine.brain.gemini import MODEL_CHAIN, THINKING_LEVELS, GeminiClient
from engine.brain.guidance import load_guidance
from engine.brain.transport import TransportError
from engine.contracts import AccountId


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


def test_three_unavailable_models_reach_the_last_one() -> None:
    transport = _Unavailable(failures=3)
    client = GeminiClient(
        transport=transport, environ={"GEMINI_API_KEY": "k"}, backoff_seconds=0
    )
    reply = client.generate_json("write")
    assert reply.model == MODEL_CHAIN[-1]
    assert reply.attempts == 4
    levels = [p["generationConfig"]["thinkingConfig"]["thinkingLevel"] for p in transport.payloads]
    assert levels == [THINKING_LEVELS[model] for model in MODEL_CHAIN]
    assert levels == ["minimal", "minimal", "low", "medium"]
