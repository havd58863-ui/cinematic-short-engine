"""The words the voice may say: the script's spoken fields, cleaned, and nothing else.

The writing rules ask for spoken fields with no camera terms, brackets or labels and
the model still drifts, so the gate lives here instead of in the prompt: the voice
stage speaks exactly what `spoken_text` returns, and every other field of the script
(`title`, `on_screen_text`, `visual_prompts`, scores) is unreachable from it.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from engine.contracts import AccountId
from engine.validation import load_script_constraints

# Links are rewritten before brackets are treated as directions: `[text](url)` keeps `text`.
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
# Bracketed stage directions, cues, notes and asides are never spoken.
_DIRECTIONS = re.compile(r"\[[^\]]*\]|\{[^}]*\}|<[^>]*>|\([^()]*\)")
# An opener that was never closed is a note that ran to the end of the field.
_UNCLOSED = re.compile(r"[\[{(<][^\]})>]*$")
_STRAY_CLOSERS = re.compile(r"[\]})>]+")
_BOLD = re.compile(r"(\*\*|__)(.+?)\1")
_ITALIC = re.compile(r"(?<![\w*])(\*|_)(?=\S)(.+?)(?<=\S)\1(?![\w*])")
_CODE = re.compile(r"`+([^`]*)`+")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_QUOTE = re.compile(r"^\s{0,3}>\s?", re.MULTILINE)
_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", re.MULTILINE)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
_SPACES = re.compile(r"\s+")
_SPACED_PUNCT = re.compile(r"\s+([,.;:!?])")


class SpokenTextError(RuntimeError):
    """The script carries no spoken words, so the voice stage has nothing to say."""


def _label_pattern(labels: Sequence[str]) -> re.Pattern[str] | None:
    """A leading `hook:` / `**cold_open:**` echo of the field name, which is never spoken."""
    names = "|".join(
        re.escape(name) for name in sorted(set(labels), key=len, reverse=True) if name
    )
    if not names:
        return None
    return re.compile(rf"^\s*(?:\*\*|__)?\s*(?:{names})\s*(?:\*\*|__)?\s*[:：]\s*", re.IGNORECASE)


def clean_spoken(value: Any, *, labels: Sequence[str] = ()) -> str:
    """One field as spoken words: no label, no markdown, no bracketed direction."""
    text = "" if value is None else str(value)
    # Emphasis first, so `**hook:**` becomes `hook:` and the label below can match it.
    text = _LINK.sub(r"\1", text)
    text = _BOLD.sub(r"\2", text)
    text = _ITALIC.sub(r"\2", text)
    text = _CODE.sub(r"\1", text)
    label = _label_pattern(labels)
    if label is not None:
        text = label.sub("", text, count=1)
    text = _DIRECTIONS.sub(" ", text)
    text = _UNCLOSED.sub(" ", text)
    text = _STRAY_CLOSERS.sub(" ", text)
    text = _HEADING.sub("", text)
    text = _QUOTE.sub("", text)
    text = _RULE.sub("", text)
    text = _BULLET.sub("", text)
    text = _SPACES.sub(" ", text)
    return _SPACED_PUNCT.sub(r"\1", text).strip()


def spoken_text(
    script: Mapping[str, Any],
    account: AccountId,
    *,
    config_dir: str | pathlib.Path | None = None,
) -> str:
    """The narration for one account: its spoken fields in order, joined, and nothing else."""
    constraints = load_script_constraints(account, config_dir=config_dir)
    labels = [
        *constraints.spoken_fields,
        *constraints.required_fields,
        *constraints.beat_budgets,
    ]
    parts = [
        clean_spoken(script.get(field), labels=labels) for field in constraints.spoken_fields
    ]
    narration = " ".join(part for part in parts if part)
    if not narration:
        raise SpokenTextError(
            f"{account.value} script has no spoken words in "
            f"{', '.join(constraints.spoken_fields)}; nothing was sent to the voice"
        )
    return narration
