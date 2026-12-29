"""Reference images before generation: one character, one scene per shot.

The plan comes from the Storyboard, lands next to the run, and is attached to
every ShotRequest so the shots share a face and a place. Providers sit behind a
small interface: the stub renders real 1080x1920 PNGs locally, and a live image
model can slot in behind the same protocol without touching the pipeline.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import pathlib
import tempfile
import uuid
from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import Field

from engine.brain.transport import Transport, TransportError, UrllibTransport
from engine.config import load_references_config
from engine.contracts import AccountId, Storyboard, StrictModel
from engine.edit.render import require_binary, run_media_command
from engine.qa.gates import probe_media
from engine.visuals.style import apply_style, assert_style_isolated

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


CLOUDFLARE_MODELS_URL = "https://developers.cloudflare.com/workers-ai/models"


def _reference_filter() -> str:
    return (
        f"scale={REFERENCE_WIDTH}:{REFERENCE_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={REFERENCE_WIDTH}:{REFERENCE_HEIGHT}"
    )


def _user_facing_errors(payload: Mapping[str, Any], model: str) -> ReferenceError:
    entries = payload.get("errors") or []
    details: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            code = entry.get("code")
            message = entry.get("message") or ""
            details.append(f"{code}: {message}" if code else str(message))
        else:
            details.append(str(entry))
    return ReferenceError(
        f"{model} refused the reference request: "
        + ("; ".join(details) if any(details) else "no error detail")
    )


def _base64_image(result: Mapping[str, Any]) -> str | None:
    """Workers AI returns `result.image` (flux) or a list under `result.images`."""
    image = result.get("image")
    if isinstance(image, str) and image.strip():
        return image
    images = result.get("images")
    if isinstance(images, list):
        for entry in images:
            if isinstance(entry, str) and entry.strip():
                return entry
            if isinstance(entry, Mapping):
                nested = entry.get("image") or entry.get("b64_json")
                if isinstance(nested, str) and nested.strip():
                    return nested
    return None


def decode_image_response(raw: bytes, *, model: str) -> bytes:
    """Accept the two shapes Workers AI can send: image bytes or base64 in JSON."""
    stripped = raw.strip()
    if stripped.startswith((b"\x89PNG", b"\xff\xd8", b"RIFF", b"GIF8")):
        return stripped

    try:
        payload = json.loads(stripped.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReferenceError(
            f"{model} returned neither an image nor JSON: {stripped[:120]!r}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise ReferenceError(f"{model} returned {type(payload).__name__}, expected an object")
    if payload.get("success") is False:
        raise _user_facing_errors(payload, model)

    result = payload.get("result")
    if not isinstance(result, Mapping):
        raise _user_facing_errors(payload, model)
    image = _base64_image(result)
    if image is None:
        raise _user_facing_errors(payload, model)

    encoded = image.split("base64,", 1)[1] if "base64," in image else image
    try:
        decoded = base64.b64decode(encoded, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ReferenceError(f"{model} returned base64 that does not decode: {exc}") from exc
    if not decoded:
        raise ReferenceError(f"{model} returned an empty image")
    return decoded


def _write_reference_png(image: bytes, output: pathlib.Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix="cine-ref-", suffix=".img", delete=False)
    temp = pathlib.Path(handle.name)
    try:
        with handle:
            handle.write(image)
        run_media_command(
            [
                require_binary("ffmpeg"),
                "-hide_banner",
                "-nostdin",
                "-y",
                "-i",
                str(temp),
                "-vf",
                _reference_filter(),
                "-frames:v",
                "1",
                str(output),
            ]
        )
    finally:
        temp.unlink(missing_ok=True)


def _multipart_body(fields: Mapping[str, str], *, boundary: str) -> bytes:
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
            f"\r\n\r\n{value}\r\n".encode()
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts)


class CloudflareReferenceProvider:
    """Live reference images from Cloudflare Workers AI (`POST /ai/run/{model}`).

    Contract pinned from developers.cloudflare.com and the published model input
    schemas (2026-12-25): `POST .../accounts/{account_id}/ai/run/{model}` with
    `Authorization: Bearer <token>`, and the body depends on the model:

    * `flux-2-klein-4b` / `flux-2-klein-9b` publish
      `{"type": "object", "required": ["multipart"], "properties": {"multipart":
      {"type": "object"}}}` — they reject JSON and demand a multipart/form-data
      body even for a prompt alone, and their `steps` is fixed at 4.
    * `flux-1-schnell` publishes `{"required": ["prompt"], "properties": {"prompt":
      {"type": "string", "maxLength": 2048}, "steps": {"type": "integer",
      "maximum": 8}}}` — plain application/json.

    The reply wraps the image as base64 in `result.image`; raw image bytes are
    accepted too. Keys come from the environment only, and the image is fitted to
    1080x1920 and stored as PNG so a reference matches the master's aspect ratio
    whatever the model's native size is.
    """

    name = "cloudflare"

    def __init__(
        self,
        *,
        config_dir: str | pathlib.Path | None = None,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self._config = load_references_config(config_dir)["cloudflare"]
        self._transport = transport or UrllibTransport()
        self._env = os.environ if environ is None else environ
        self._model = self._known_model(model or self._config["default_model"])
        self._timeout = timeout or self._config["timeout_seconds"]

    def _known_model(self, slug: str) -> str:
        models = self._config["models"]
        if slug not in models:
            raise ReferenceError(
                f"{slug!r} is not in the references.yaml model list "
                f"({', '.join(models)}); see {CLOUDFLARE_MODELS_URL}"
            )
        return slug

    @property
    def model(self) -> str:
        return self._model

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    def credentials(self) -> tuple[str, str]:
        account_env = self._config["account_env"]
        token_env = self._config["token_env"]
        account = self._env.get(account_env)
        token = self._env.get(token_env)
        missing = [
            name for name, value in ((account_env, account), (token_env, token)) if not value
        ]
        if missing:
            raise ReferenceError(
                "Cloudflare reference images need "
                + " and ".join(missing)
                + " in the environment (keys never live in code or config)"
            )
        return str(account), str(token)

    def create(self, request: ReferenceRequest) -> ReferenceImage:
        account, token = self.credentials()
        url = f"{self._config['base_url']}/accounts/{account}/ai/run/{self._model}"
        headers = {"Authorization": f"Bearer {token}"}
        model_config = self._config["models"][self._model]
        payload: dict[str, Any] | bytes
        if model_config["transport"] == "multipart":
            boundary = uuid.uuid4().hex
            fields = {"prompt": request.prompt}
            for dimension in ("width", "height"):
                if model_config[dimension] is not None:
                    fields[dimension] = str(model_config[dimension])
            payload = _multipart_body(fields, boundary=boundary)
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        else:
            payload = {"prompt": request.prompt}
            if model_config["steps"]:
                payload["steps"] = model_config["steps"]

        try:
            raw = self._transport.request_bytes(
                "POST", url, payload, timeout=self._timeout, headers=headers
            )
        except TransportError as exc:
            if exc.status == 429:
                raise ReferenceError(
                    f"Cloudflare rate limit or daily quota is exhausted for "
                    f"{self._model} (HTTP 429): {exc}"
                ) from exc
            raise ReferenceError(
                f"Cloudflare reference call for {self._model} failed: {exc}"
            ) from exc

        image = decode_image_response(raw, model=self._model)
        _write_reference_png(image, request.output_path)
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


def _styled_reference_prompt(prompt: str, account: Any) -> str:
    """Reference images carry the account's art direction, and only that account's."""
    styled = apply_style(prompt, account)
    assert_style_isolated(styled, account)
    return styled


def character_prompt(storyboard: Storyboard) -> str:
    return _styled_reference_prompt(
        f"Recurring protagonist for the {storyboard.account.value} account: one face, "
        "one wardrobe, consistent across every shot of this piece.",
        storyboard.account,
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
                prompt=_styled_reference_prompt(
                    f"Scene reference for {shot.name}: {shot.prompt}"[:200], storyboard.account
                ),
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
