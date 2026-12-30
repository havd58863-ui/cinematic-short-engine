"""The value a writer returns, shared so every writer answers the same shape."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from engine.contracts import StrictModel


class ScriptReply(StrictModel):
    model: str
    payload: dict[str, Any]
    attempts: int = Field(ge=1)
    # Why the first choice did not answer, when a provider moved down its list.
    fallback_reason: str | None = None
    # Which provider actually answered, so provenance never guesses from the model name.
    provider: str = "unknown"
