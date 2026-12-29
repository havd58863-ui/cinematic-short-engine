"""Art direction for generation: one account's guide, injected at every prompt seam.

The guide lives in `config/style_guide/<account>/style.yaml` and is loaded only for
the account that declares it, so `account_02_storytelling` keeps its own visual DNA
untouched. Every prompt that reaches a model passes `apply_style` (which is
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

# Phrases that carry account 02's storybook identity (its `visual.master_language`).
# A psychology prompt may never wear them; the reverse direction uses the guide's
# own markers. Two markers, or the guide's own opening sentence, is a leak; a single
# shared colour word is a coincidence and must not abort a paid shot.
STORYTELLING_MARKERS = ("storybook realism", "cinematic storybook", "warm nostalgic")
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
    if str(account) == STORYTELLING:
        signature = " ".join(style_prefix(PSYCHOLOGY, config_dir=config_dir).split())
        return signature[:SIGNATURE_CHARS].lower(), _markers(PSYCHOLOGY, config_dir=config_dir)
    return "", STORYTELLING_MARKERS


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
