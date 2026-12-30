"""Lay shots and captions over the narration, whatever its real length is.

A publish run follows the mastered voice wherever it lands between 60 and 120 s:
the cut is never retimed to hit a number, because speeding the voice up to fit is
audible. Only a narration outside 30-125 s is refused, since that means a beat was
lost or the script ran away. An explicit 5-8 s duration stays as the test clip:
three shots, one caption each.
"""

from __future__ import annotations

import math
import pathlib
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from engine.contracts import AccountId
from engine.edit.render import MediaError, require_binary
from engine.visuals.style import apply_style

PUBLISH_MIN_SECONDS = 60.0
PUBLISH_MAX_SECONDS = 120.0
# A publish cut is expected inside the band above, but only these limits fail the run.
HARD_MIN_SECONDS = 30.0
HARD_MAX_SECONDS = 125.0
WORDS_PER_SECOND = 2.35  # estimate only; the mastered audio decides
SHOT_SECONDS = 8.0
CAPTION_WORDS = 6
HEADLINE_SECONDS = 3.0
FPS = 30


@dataclass(frozen=True)
class Shot:
    name: str
    beat: str
    prompt: str
    start: float
    duration: float


@dataclass(frozen=True)
class Caption:
    start: float
    end: float
    text: str


def sanitize(text: str, limit: int = 180) -> str:
    cleaned = " ".join(str(text).replace("{", " ").replace("}", " ").replace("\\", " ").split())
    return cleaned[:limit] or "The line continues without words."


def estimate_seconds(words: int) -> float:
    return min(max(words / WORDS_PER_SECOND, PUBLISH_MIN_SECONDS + 1), PUBLISH_MAX_SECONDS - 1)


def audio_seconds(path: pathlib.Path) -> float:
    command = [require_binary("ffprobe"), "-v", "error", "-show_entries", "format=duration",
               "-of", "csv=p=0", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        raise MediaError(f"ffprobe could not read the length of {path}")
    return float(result.stdout.strip())


def publish_seconds(path: pathlib.Path) -> float:
    """The narration length the whole cut follows: no retiming, only a broken length fails."""
    seconds = audio_seconds(path)
    if not HARD_MIN_SECONDS <= seconds <= HARD_MAX_SECONDS:
        raise MediaError(
            f"narration is {seconds:.1f}s, outside the {HARD_MIN_SECONDS:.0f}-"
            f"{HARD_MAX_SECONDS:.0f}s a script can produce; rewrite the script length"
        )
    return seconds


def _visual_prompts(script: Mapping[str, Any]) -> dict[str, str]:
    entries = script.get("visual_prompts")
    if not isinstance(entries, list):
        return {}
    return {
        str(entry.get("beat")): str(entry["visual_prompt"]).strip()
        for entry in entries
        if isinstance(entry, Mapping) and str(entry.get("visual_prompt") or "").strip()
    }


def _headlines(script: Mapping[str, Any]) -> list[str]:
    entries = script.get("on_screen_text")
    if not isinstance(entries, list):
        return []
    return [sanitize(e, 60).upper() for e in entries if isinstance(e, str) and e.strip()]


def _snap(seconds: float) -> float:
    """Frame-aligned edges keep many concatenated clips from drifting off the audio."""
    return round(round(seconds * FPS) / FPS, 3)


def _prompt(
    script: Mapping[str, Any],
    visual: str,
    beat: str,
    text: str,
    account: str | AccountId | None = None,
) -> str:
    """One shot prompt that names this beat's own line, whatever the references are."""
    line = f'The {beat.replace("_", " ")} beat says: "{sanitize(text, 600)}".'
    base = f"{visual}. {line}" if visual else line
    setting = script.get("visual_metaphor") or script.get("world")
    if setting:
        base = f"{base} Setting: {sanitize(str(setting), 300)}"
    return apply_style(sanitize(base, 1900), account) if account else sanitize(base, 1900)


def beats_without_shots(
    script: Mapping[str, Any], fields: Sequence[str], shots: Sequence[Shot]
) -> list[str]:
    """Spoken beats that carry words but no shot of their own.

    A capacity switch to the no-reference model still needs one independent shot per
    paragraph, so the direction stage refuses a plan that leaves a beat uncovered.
    """
    covered = {shot.beat for shot in shots}
    return [
        field
        for field in fields
        if str(script.get(field, "")).strip() and field not in covered
    ]


def test_clip(
    script: Mapping[str, Any],
    beats: Sequence[str],
    total: float,
    *,
    account: str | AccountId | None = None,
) -> tuple[list[Shot], list[Caption]]:
    """The short technical clip: one shot and one caption per picked beat."""
    visuals, headlines = _visual_prompts(script), _headlines(script)
    segment = round(total / len(beats), 3)
    shots, captions = [], []
    for index, beat in enumerate(beats):
        start = round(segment * index, 3)
        duration = segment if index < len(beats) - 1 else round(total - start, 3)
        text = sanitize(script.get(beat, ""))
        prompt = _prompt(script, visuals.get(beat, ""), beat, text, account)
        shots.append(Shot(f"shot_{index + 1:02d}_{beat}", beat, prompt, start, duration))
        caption = f"{headlines[index]}\n{text}"[:200] if index < len(headlines) else text
        captions.append(Caption(round(start + 0.2, 3), round(start + duration - 0.2, 3), caption))
    return shots, captions


def publish_cut(
    script: Mapping[str, Any],
    fields: Sequence[str],
    total: float,
    *,
    account: str | AccountId | None = None,
) -> tuple[list[Shot], list[Caption]]:
    """Share the timeline between beats by word count: ~8 s shots, short captions."""
    visuals, headlines = _visual_prompts(script), _headlines(script)
    words = {field: sanitize(script.get(field, ""), 2000).split() for field in fields}
    count = sum(len(items) for items in words.values())
    shots: list[Shot] = []
    captions: list[Caption] = []
    spoken, visual = 0, ""
    for beat in fields:
        items = words[beat]
        start = _snap(total * spoken / count)
        end = _snap(total * (spoken + len(items)) / count)
        visual = visuals.get(beat, visual)
        parts = max(1, math.ceil((end - start) / SHOT_SECONDS))
        edges = [_snap(start + (end - start) * i / parts) for i in range(parts + 1)]
        for part, (left, right) in enumerate(zip(edges, edges[1:], strict=False), start=1):
            prompt = _prompt(script, visual, beat, " ".join(items), account)
            if parts > 1:
                prompt = f"{prompt}. New angle {part} of {parts}"
            name = f"shot_{len(shots) + 1:02d}_{beat}"
            shots.append(Shot(name, beat, prompt, left, round(right - left, 3)))
        for offset in range(0, len(items), CAPTION_WORDS):
            chunk = items[offset : offset + CAPTION_WORDS]
            left = round(total * (spoken + offset) / count, 3)
            right = round(total * (spoken + offset + len(chunk)) / count, 3)
            captions.append(Caption(left, right, " ".join(chunk)))
        spoken += len(items)

    for index, headline in enumerate(headlines):
        target = total * index / len(headlines)
        for position, cap in enumerate(captions):
            if target <= cap.start < target + HEADLINE_SECONDS:
                text = f"{headline}\n{cap.text}"[:200]
                captions[position] = Caption(cap.start, cap.end, text)
    return shots, captions
