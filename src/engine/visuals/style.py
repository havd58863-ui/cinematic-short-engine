"""Art direction for generation: each account's own guide, injected at every prompt seam.

The guides live in `config/style_guide/<account>/style.yaml` and are loaded only for
the account that declares them, so neither account can read, or silently wear, the
other's look. Every prompt that reaches a model passes `apply_style` (which is
idempotent, because direction, references and shots all call it) and
`assert_style_isolated` (which refuses a prompt carrying the other account's look).
"""

from __future__ import annotations

import functools
from typing import Any

from engine.config import load_style_guide

PSYCHOLOGY = "account_01_psychology"
STORYTELLING = "account_02_storytelling"
MAX_PROMPT_CHARS = 1900
_PROMPT_SEPARATOR = "\n\nArt direction: "

# Fallbacks for a config tree that carries no guide (a partial fixture, never production):
# the markers of each account's published guide, so isolation still has something to say.
PSYCHOLOGY_MARKERS = (
    "poetic stillness",
    "luminous contemplative",
    "the luminous thread",
    "muted sage",
    "mineral blue",
    "warm ivory",
)
STORYTELLING_MARKERS = (
    "lantern anime",
    "emberlit",
    "painterly anime",
    "lantern amber",
    "wool cream",
    "barn red",
    "spruce green",
    "night slate",
)
SIGNATURE_CHARS = 63


class StyleIsolationError(RuntimeError):
    """A prompt carries another account's visual identity."""


@functools.lru_cache(maxsize=16)
def _cached_guide(account: str, config_dir: str | None) -> dict[str, Any] | None:
    return load_style_guide(account, config_dir)


def style_guide(
    account: str | Any, *, config_dir: str | None = None
) -> dict[str, Any] | None:
    """The guide bound to this account, or None when the account has none."""
    return _cached_guide(str(account), config_dir)


def style_prefix(account: str | Any, *, config_dir: str | None = None) -> str:
    guide = style_guide(account, config_dir=config_dir)
    return "" if guide is None else str(guide["prompt_prefix"])


def negative_prompt(account: str | Any, *, config_dir: str | None = None) -> str | None:
    guide = style_guide(account, config_dir=config_dir)
    return None if guide is None else str(guide["negative_prompt"])


def _markers(account: str | Any, *, config_dir: str | None = None) -> tuple[str, ...]:
    guide = style_guide(account, config_dir=config_dir)
    return () if guide is None else tuple(guide["isolation_markers"])


def apply_style(prompt: str, account: str | Any, *, config_dir: str | None = None) -> str:
    """Attach the account's art direction to a prompt; a no-op for an account without one.

    The shot's own description keeps its room: when the pair would overflow, the
    style tail is what gets shortened, never the sentence that names the beat.
    """
    raw = str(prompt)
    text = " ".join(raw.split())
    prefix = " ".join(style_prefix(account, config_dir=config_dir).split())
    if not prefix:
        return text[:MAX_PROMPT_CHARS]
    if prefix[:60] in text:
        # Direction, references and shots all inject; only the first one may rewrite.
        return raw.strip()[:MAX_PROMPT_CHARS]
    room = MAX_PROMPT_CHARS - len(text) - len(_PROMPT_SEPARATOR)
    if room < 80:
        return text[:MAX_PROMPT_CHARS]
    return f"{text}{_PROMPT_SEPARATOR}{prefix[:room]}"


def _foreign_identity(account: str | Any, *, config_dir: str | None = None) -> tuple[str, tuple[str, ...]]:
    """The other account's opening signature and the phrases that name its look."""
    other = PSYCHOLOGY if str(account) == STORYTELLING else STORYTELLING
    signature = " ".join(style_prefix(other, config_dir=config_dir).split())
    markers = _markers(other, config_dir=config_dir)
    if not markers:
        markers = PSYCHOLOGY_MARKERS if other == PSYCHOLOGY else STORYTELLING_MARKERS
    return signature[:SIGNATURE_CHARS].lower(), markers


def assert_style_isolated(
    text: str, account: str | Any, *, config_dir: str | None = None
) -> None:
    """Refuse a prompt that wears the other account's look.

    The guide's own opening sentence can only arrive by injection, so it is decisive on
    its own; the looser identity words need two hits before they count as a leak.
    """
    lowered = " ".join(str(text).lower().split())
    signature, markers = _foreign_identity(account, config_dir=config_dir)
    hits = sorted({marker for marker in markers if marker.lower() in lowered})
    if not (signature and signature in lowered) and len(hits) < 2:
        return
    owner = PSYCHOLOGY if str(account) == STORYTELLING else STORYTELLING
    detail = ", ".join(hits) if hits else "the guide's opening sentence"
    raise StyleIsolationError(
        f"a prompt for {str(account)} carries {owner} visual identity ({detail}); "
        "account style must never leak between accounts"
    )
