"""Reference images before generation: one character, one scene per shot.

The plan comes from the Storyboard, lands next to the run, and is attached to
every ShotRequest so the shots share a face and a place. Providers sit behind a
small interface: the stub renders real 1080x1920 PNGs locally, and a live image
model can slot in behind the same protocol without touching the pipeline.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Protocol

from pydantic import Field

from engine.contracts import AccountId, Storyboard, StrictModel
from engine.edit.render import require_binary, run_media_command
from engine.qa.gates import probe_media

REFERENCES_NAME = "references.json"
REFERENCES_DIR = "references"
REFERENCE_WIDTH = 1080
REFERENCE_HEIGHT = 1920


class ReferenceError(RuntimeError):
    """A reference cannot be produced or read back."""


class ReferenceImage(StrictModel):
    role: str = Field(pattern="^(character|scene)$")
    shot_id: str | None = None
    path: str
    prompt: str
    provider: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class ReferenceRequest(StrictModel):
    account: AccountId
    role: str = Field(pattern="^(character|scene)$")
    shot_id: str | None = None
    prompt: str = Field(min_length=8, max_length=2000)
    output_path: pathlib.Path


class ReferenceProvider(Protocol):
    name: str

    def create(self, request: ReferenceRequest) -> ReferenceImage: ...


class StubReferenceProvider:
    """Deterministic local stills: a real PNG, tinted from the prompt hash."""

    name = "stub"

    def create(self, request: ReferenceRequest) -> ReferenceImage:
        binary = require_binary("ffmpeg")
        hue = int(hashlib.sha256(request.prompt.encode("utf-8")).hexdigest()[:4], 16) % 360
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                binary,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s={REFERENCE_WIDTH}x{REFERENCE_HEIGHT}:r=30",
                "-vf",
                f"hue=h={hue}",
                "-frames:v",
                "1",
                str(request.output_path),
            ]
        )
        if not request.output_path.is_file():
            raise ReferenceError(f"Stub reference produced no image at {request.output_path}")
        probe = probe_media(request.output_path)
        return ReferenceImage(
            role=request.role,
            shot_id=request.shot_id,
            path=str(request.output_path),
            prompt=request.prompt,
            provider=self.name,
            width=probe.width,
            height=probe.height,
        )


def character_prompt(storyboard: Storyboard) -> str:
    return (
        f"Recurring protagonist for the {storyboard.account.value} account: one face, "
        "one wardrobe, consistent across every shot of this piece."
    )


def reference_requests(
    storyboard: Storyboard, *, output_dir: str | pathlib.Path
) -> list[ReferenceRequest]:
    directory = pathlib.Path(output_dir) / REFERENCES_DIR
    requests = [
        ReferenceRequest(
            account=storyboard.account,
            role="character",
            prompt=character_prompt(storyboard),
            output_path=directory / "character.png",
        )
    ]
    for shot in storyboard.shots:
        requests.append(
            ReferenceRequest(
                account=storyboard.account,
                role="scene",
                shot_id=shot.name,
                prompt=f"Scene reference for {shot.name}: {shot.prompt}"[:200],
                output_path=directory / f"{shot.name}_scene.png",
            )
        )
    return requests


def load_references(output_dir: str | pathlib.Path) -> list[ReferenceImage]:
    path = pathlib.Path(output_dir) / REFERENCES_NAME
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [ReferenceImage.model_validate(entry) for entry in payload]


def ensure_references(
    storyboard: Storyboard,
    *,
    output_dir: str | pathlib.Path,
    provider: ReferenceProvider,
) -> list[ReferenceImage]:
    """Reuse images already on disk; produce only what is missing."""
    output = pathlib.Path(output_dir)
    cached = {image.path: image for image in load_references(output)}
    images: list[ReferenceImage] = []
    for request in reference_requests(storyboard, output_dir=output):
        existing = cached.get(str(request.output_path))
        if existing is not None and pathlib.Path(existing.path).is_file():
            images.append(existing)
            continue
        images.append(provider.create(request))
    (output / REFERENCES_NAME).write_text(
        json.dumps([image.model_dump(mode="json") for image in images], indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return images


def references_for_shot(
    images: list[ReferenceImage], shot_id: str
) -> list[pathlib.Path]:
    """The shared character reference first, then this shot's scene reference."""
    ordered = [image for image in images if image.role == "character"]
    ordered += [image for image in images if image.role == "scene" and image.shot_id == shot_id]
    return [pathlib.Path(image.path) for image in ordered]
