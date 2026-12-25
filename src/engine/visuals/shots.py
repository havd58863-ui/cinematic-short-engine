"""Shot generation: one interface, a Reactor adapter and a deterministic stub.

The Reactor adapter reads its key from `REACTOR_API_KEY` (environment only) and
posts to `REACTOR_BASE_URL`. Its reply contract is `{"video_base64": ...}` — the
endpoint must be confirmed against the live reactor_sdk documentation before a
paid run, which is exactly why the stub exists and is the default.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import pathlib
from collections.abc import Mapping
from typing import Protocol

from pydantic import Field

from engine.brain.transport import Transport, TransportError, UrllibTransport
from engine.contracts import AccountId, StrictModel
from engine.edit.render import require_binary, run_media_command
from engine.visuals.checks import ShotCheck, check_shot

REACTOR_API_KEY_ENV = "REACTOR_API_KEY"
REACTOR_BASE_URL_ENV = "REACTOR_BASE_URL"
DEFAULT_REACTOR_BASE_URL = "https://api.reactor.inc/v1"
MIN_SHOT_BYTES = 1024


class ShotError(RuntimeError):
    """A shot provider cannot run as configured, or its reply is unusable."""


class ShotRequest(StrictModel):
    account: AccountId
    shot_id: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=8, max_length=2000)
    duration_seconds: float = Field(gt=0, le=30)
    output_path: pathlib.Path
    aspect_ratio: str = Field(default="9:16", pattern="^[0-9]+:[0-9]+$")


class ShotResult(StrictModel):
    shot_id: str
    path: str
    provider: str
    duration_seconds: float = Field(gt=0)
    check: ShotCheck


class ShotProvider(Protocol):
    name: str

    def generate(self, request: ShotRequest) -> ShotResult: ...


def _write_shot(request: ShotRequest, payload: bytes, provider: str) -> ShotResult:
    if len(payload) < MIN_SHOT_BYTES:
        raise ShotError(f"{provider} returned {len(payload)} bytes, too small to be a shot")
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    request.output_path.write_bytes(payload)
    return ShotResult(
        shot_id=request.shot_id,
        path=str(request.output_path),
        provider=provider,
        duration_seconds=request.duration_seconds,
        check=check_shot(request.output_path),
    )


class ReactorProvider:
    name = "reactor"

    def __init__(
        self,
        *,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        base_url: str | None = None,
    ) -> None:
        self._transport = transport or UrllibTransport()
        self._env = os.environ if environ is None else environ
        self._timeout = timeout
        configured = base_url or self._env.get(REACTOR_BASE_URL_ENV) or DEFAULT_REACTOR_BASE_URL
        self._base_url = configured.rstrip("/")

    def api_key(self) -> str:
        key = self._env.get(REACTOR_API_KEY_ENV)
        if not key:
            raise ShotError(
                f"No Reactor key in the environment; set {REACTOR_API_KEY_ENV} "
                "(keys never live in code or config)"
            )
        return key

    def generate(self, request: ShotRequest) -> ShotResult:
        api_key = self.api_key()
        payload = {
            "prompt": request.prompt,
            "aspect_ratio": request.aspect_ratio,
            "duration_seconds": request.duration_seconds,
            "reply_format": "base64",
        }
        try:
            response = self._transport.post_json(
                f"{self._base_url}/shots",
                payload,
                timeout=self._timeout,
                headers={"Authorization": f"Bearer {api_key}"},
            )
        except TransportError as exc:
            raise ShotError(f"Reactor request failed: {exc}") from exc
        encoded = response.get("video_base64")
        if not isinstance(encoded, str) or not encoded:
            raise ShotError("Reactor response carried no video_base64")
        try:
            video = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ShotError("Reactor returned video that is not valid base64") from exc
        return _write_shot(request, video, self.name)


class StubShotProvider:
    """Deterministic local shots: a real H.264 clip tinted from the prompt hash."""

    name = "stub"

    def __init__(self, *, preset: str = "veryfast") -> None:
        self._preset = preset

    def generate(self, request: ShotRequest) -> ShotResult:
        binary = require_binary("ffmpeg")
        digest = hashlib.sha256(request.prompt.encode("utf-8")).hexdigest()
        hue = int(digest[:4], 16) % 360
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
                f"testsrc2=s=1080x1920:r=30:d={request.duration_seconds:.3f}",
                "-vf",
                f"hue=h={hue}",
                "-c:v",
                "libx264",
                "-preset",
                self._preset,
                "-pix_fmt",
                "yuv420p",
                str(request.output_path),
            ]
        )
        return ShotResult(
            shot_id=request.shot_id,
            path=str(request.output_path),
            provider=self.name,
            duration_seconds=request.duration_seconds,
            check=check_shot(request.output_path),
        )
