"""Shot generation: one interface, an economical Reactor adapter and a stub.

Reactor contract pinned from docs.reactor.inc (billing, authentication, create a
session, end a session, Python SDK) on 2026-12-25:

  POST   {base}/tokens          Reactor-API-Key: rk_...  -> {"jwt", "expires_at"}
  POST   {base}/sessions        Bearer <jwt>             -> {"session_id", "state"}
  DELETE {base}/sessions/{id}   Bearer <jwt>             ends it in any state

Reactor bills per GPU-second while a session holds a GPU, and a recoverable
disconnect keeps billing because the GPU stays reserved. So every shot mints a
token that may create exactly one session, opens one session, and ends it in a
`finally` block; Python's `disconnect()` has no recoverable option either. The
token also carries a hard `max_session_duration_seconds` cap, so a crashed
process cannot bill past that ceiling.

Cheapest-first model policy lives in `config/reactor.yaml`: the default model
must sit on the cheapest tier, and a shot that carries reference images switches
to the model that accepts them.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from pydantic import Field

from engine.brain.transport import Transport, TransportError, UrllibTransport
from engine.config import load_reactor_config
from engine.contracts import AccountId, StrictModel
from engine.edit.render import require_binary, run_media_command
from engine.visuals.checks import ShotCheck, check_shot
from engine.visuals.style import apply_style, assert_style_isolated
from engine.visuals.upscale import UpscaleResult

REACTOR_API_KEY_ENV = "REACTOR_API_KEY"
RATE_LIMIT_STATUS = 429
SESSION_ATTEMPTS = 3
RETRY_AFTER_CAP = 60.0
RETRY_BACKOFF_SECONDS = 2.0
REFUSAL_FIELDS = ("error", "message", "reason", "quota_type", "limit", "current")
REACTOR_BASE_URL_ENV = "REACTOR_BASE_URL"
MIN_SHOT_BYTES = 1024
MAX_REFERENCES = 9


class ShotError(RuntimeError):
    """A shot provider cannot run as configured, or its reply is unusable."""


class ShotRequest(StrictModel):
    account: AccountId
    shot_id: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=8, max_length=2000)
    duration_seconds: float = Field(gt=0, le=30)
    output_path: pathlib.Path
    aspect_ratio: str = Field(default="9:16", pattern="^[0-9]+:[0-9]+$")
    references: list[pathlib.Path] = Field(default_factory=list, max_length=MAX_REFERENCES)


class FrameFit(StrictModel):
    """What one shot had to do to keep a single frame size for the whole file."""

    frames: int = Field(ge=0)
    frames_resized: int = Field(default=0, ge=0)
    from_sizes: list[str] = Field(default_factory=list)
    to_size: str


class ShotResult(StrictModel):
    shot_id: str
    path: str
    provider: str
    duration_seconds: float = Field(gt=0)
    check: ShotCheck
    model: str | None = None
    estimated_usd: float | None = Field(default=None, ge=0)
    references: list[str] = Field(default_factory=list)
    skipped_references: list[str] = Field(default_factory=list)
    # Why a shot is not on the model that was asked for, e.g. a capacity switch.
    fallback_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    upscale: UpscaleResult | None = None
    # Set when a frame size change mid-shot was absorbed instead of aborting the shot.
    fit: FrameFit | None = None
    # A shot this run kept from disk and did not pay for again.
    reused: bool = False


class ShotProvider(Protocol):
    name: str

    def generate(self, request: ShotRequest) -> ShotResult: ...


class CaptureRunner(Protocol):
    def capture(
        self,
        *,
        session_id: str,
        jwt: str,
        model: str,
        prompt: str,
        prompt_command: str,
        start_command: str,
        references: Sequence[pathlib.Path],
        seconds: float,
        output: pathlib.Path,
        max_session_seconds: float,
    ) -> FrameFit | None: ...


def _already_ended(message: str) -> bool:
    """A session the SDK already closed answers 404/409; that is success here."""
    return re.search(r"\b(404|409)\b", message) is not None


def _refusal_detail(exc: Exception) -> str:
    """The fields a refusal explains itself with, read from the body the API sent."""
    body = getattr(exc, "body", None)
    parsed: Any = None
    if body:
        with contextlib.suppress(json.JSONDecodeError, TypeError):
            parsed = json.loads(body)
    if isinstance(parsed, Mapping):
        fields = dict(parsed)
        nested = fields.get("error")
        if isinstance(nested, Mapping):
            fields = {**fields, **nested}
        explained = [
            f"{name}={fields[name]}"
            for name in REFUSAL_FIELDS
            if fields.get(name) not in (None, "", {}, [])
        ]
        if explained:
            return ", ".join(explained)
    text = " ".join(str(body or "").split())
    return text[:400] or "the API sent no explanation"


def _retry_after(exc: Exception) -> float | None:
    value = getattr(exc, "retry_after", None)
    if isinstance(value, int | float) and value >= 0:
        return float(value)
    return None


def _retry_hint(exc: Exception) -> str:
    asked = _retry_after(exc)
    return f"Retry-After {asked:.0f}s" if asked is not None else "no Retry-After header"


def _is_rate_limit(exc: Exception) -> bool:
    return getattr(exc, "status", None) == RATE_LIMIT_STATUS or bool(
        re.search(r"\b429\b", str(exc))
    )


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Wait what the server asked for, never longer than the cap, else grow the backoff."""
    asked = _retry_after(exc)
    if asked is not None:
        return min(asked, RETRY_AFTER_CAP)
    return min(RETRY_BACKOFF_SECONDS * attempt, RETRY_AFTER_CAP)


def _rate_limited(slug: str, exc: Exception, *, attempts: int = 1) -> ShotError:
    when = "on the first attempt" if attempts == 1 else f"after all {attempts} session attempts"
    return ShotError(
        f"Reactor refused {slug} with 429 (rate limit) {when}, "
        f"{_retry_hint(exc)}: {_refusal_detail(exc)}"
    )


def _budget_or_quota_error(slug: str, exc: Exception) -> Exception:
    """Payment, credential and rate answers that no retry can fix stop the run at once."""
    status = getattr(exc, "status", None)
    message = str(exc)
    if status == 402 or re.search(r"\b402\b", message):
        return ShotError(
            f"Reactor refused {slug} with 402 (payment required); stopping before any more "
            f"GPU time is billed: {_refusal_detail(exc)}"
        )
    if _is_rate_limit(exc):
        return _rate_limited(slug, exc)
    if status in (401, 403) or re.search(r"\b(401|403)\b", message):
        return ShotError(
            f"Reactor refused {slug} with {status or '401/403'} (credentials): "
            f"{_refusal_detail(exc)}"
        )
    return exc


def _check_shot_file(path: pathlib.Path, provider: str) -> ShotCheck:
    """Prove the file is real video; the master size is checked after the HD lift."""
    if not path.is_file():
        raise ShotError(f"{provider} produced no file at {path}")
    if path.stat().st_size < MIN_SHOT_BYTES:
        raise ShotError(f"{provider} produced {path.stat().st_size} bytes, too small to be a shot")
    return check_shot(path, min_width=1, min_height=1)


def _styled_prompt(request: ShotRequest) -> str:
    """The prompt a model receives: the account's art direction, never the other account's."""
    styled = apply_style(request.prompt, request.account)
    assert_style_isolated(styled, request.account)
    return styled


def _capacity_shortage(message: str, phrases: Sequence[str]) -> bool:
    """A 429 that says the servers have no free GPU — and nothing else.

    Payment (402), credentials (401/403) and quota answers are not capacity: a switch
    would hide a problem the owner has to fix, so only a capacity phrase qualifies.
    """
    lowered = message.lower()
    if not any(phrase in lowered for phrase in phrases):
        return False
    if re.search(r"\b(402|401|403)\b", lowered):
        return False
    if any(marker in lowered for marker in ("quota", "insufficient_quota", "credit", "payment")):
        return False
    return re.search(r"\b429\b", lowered) is not None


def _frame_geometry(frame: Any) -> tuple[int, int, int]:
    """The frame's real shape, checked before a byte of it reaches ffmpeg."""
    shape = getattr(frame, "shape", None)
    if not shape or len(shape) != 3:
        raise ShotError(
            f"Reactor delivered a frame with shape {shape!r}; expected (height, width, channels)"
        )
    height, width, channels = (int(value) for value in shape)
    if height <= 0 or width <= 0:
        raise ShotError(
            f"Reactor delivered an empty {width}x{height} frame; a shot needs real pixels"
        )
    dtype = getattr(frame, "dtype", None)
    if dtype is not None and str(dtype) != "uint8":
        raise ShotError(
            f"Reactor delivered {width}x{height} frames of dtype {dtype}; rgb24 needs uint8"
        )
    if channels not in (3, 4):
        raise ShotError(
            f"Reactor delivered {width}x{height} frames with {channels} channels; "
            "expected RGB (3) or RGBA (4)"
        )
    return height, width, channels


def _fit_frame(frame: Any, height: int, width: int) -> Any:
    """Stretch one frame to the shot's frame size with nearest-neighbour sampling.

    `libx264` needs one fixed frame size for the whole file, and a session can resize
    its track mid-shot (a live run went 1280x720 then 1280x704). Throwing the paid
    frames away is worse than a 2% stretch, so the late frames are resampled to the
    geometry the first frame set. numpy is already in the core image (reactor-sdk
    delivers frames as arrays), so this adds no dependency.
    """
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - numpy ships in the core image
        raise ShotError(
            "a frame changed size mid-shot and numpy is missing, so it cannot be "
            "resized to the shot's frame size"
        ) from exc
    source_height, source_width = int(frame.shape[0]), int(frame.shape[1])
    rows = (np.arange(height) * source_height // height).clip(max=source_height - 1)
    columns = (np.arange(width) * source_width // width).clip(max=source_width - 1)
    try:
        return frame[np.ix_(rows, columns)]
    except (IndexError, TypeError, ValueError) as exc:
        raise ShotError(
            f"a {source_width}x{source_height} frame cannot be resized to "
            f"{width}x{height}; expected a numpy array"
        ) from exc


def _frame_bytes(frame: Any, channels: int) -> bytes:
    """rgb24 bytes; an RGBA frame loses its alpha channel."""
    if channels == 3:
        return frame.tobytes()
    try:
        return frame[..., :3].tobytes()
    except TypeError as exc:
        raise ShotError(
            "Reactor delivered a 4-channel frame that cannot be sliced down to RGB; "
            "expected a numpy array"
        ) from exc


def _stderr_tail(text: str, *, lines: int = 6, limit: int = 900) -> str:
    picked = [line.strip() for line in text.splitlines() if line.strip()][-lines:]
    return " | ".join(picked)[-limit:] or "(ffmpeg said nothing)"


def _encode_frames(frames: Sequence[Any], output: pathlib.Path, *, fps: int) -> FrameFit:
    """Pipe the session's video frames into one H.264 file.

    The SDK hands over whatever the track delivers: RGB or RGBA, uint8, and sometimes an
    odd width or height. libx264 with yuv420p needs one fixed even frame size, so the
    first frame decides the geometry, ffmpeg pads an odd size by a pixel instead of
    refusing the file, and a frame that arrives at another size is stretched to the
    first one (the session resized its own track) instead of discarding the paid shot.
    """
    if not frames:
        raise ShotError("Encoding the shot needs at least one frame")
    height, width, channels = _frame_geometry(frames[0])
    # A live run writes into runs/<id>/shots/, which the capture never created:
    # ffmpeg then failed with "No such file or directory" instead of a video.
    output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            require_binary("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    broken: BrokenPipeError | None = None
    resized = 0
    from_sizes: list[str] = []
    try:
        try:
            stdin = process.stdin
            assert stdin is not None
            for frame in frames:
                shape = _frame_geometry(frame)
                if (shape[0], shape[1]) != (height, width):
                    frame = _fit_frame(frame, height, width)
                    resized += 1
                    arrived = f"{shape[1]}x{shape[0]}"
                    if arrived not in from_sizes:
                        from_sizes.append(arrived)
                stdin.write(_frame_bytes(frame, shape[2]))
        except BrokenPipeError as exc:
            # ffmpeg stopped reading; its stderr below says why.
            broken = exc
        finally:
            with contextlib.suppress(OSError):
                if process.stdin is not None:
                    process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
        code = process.wait()
        if code != 0 or broken is not None:
            reason = f"exit {code}" if code != 0 else "the pipe closed early"
            raise ShotError(
                f"ffmpeg could not encode {len(frames)} frames of "
                f"{width}x{height}x{channels} ({reason}): {_stderr_tail(stderr)}"
            )
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stderr is not None:
            process.stderr.close()
    return FrameFit(
        frames=len(frames),
        frames_resized=resized,
        from_sizes=from_sizes,
        to_size=f"{width}x{height}",
    )


class SdkCaptureRunner:
    """reactor-sdk capture for one shot: adopt the session and record its track.

    Verified against the pinned `reactor-sdk==1.10.0` API: `Reactor(model_name=…,
    jwt=…, max_session_duration_seconds=…)`, `await connect(session_id=…)`,
    `tracks.with_kind("video").with_direction("recvonly").one()`, `on_frame`,
    `send_command`, and the async context manager that closes on exit.
    """

    def __init__(
        self,
        *,
        fps: int = 30,
        grace_seconds: float = 10.0,
        reactor_class: Any = None,
    ) -> None:
        self._fps = fps
        self._grace = grace_seconds
        self._reactor_class = reactor_class

    def _load(self):
        if self._reactor_class is not None:
            return self._reactor_class
        try:
            from reactor_sdk import Reactor
        except ImportError as exc:
            raise ShotError(
                "reactor-sdk is not installed; a live Reactor shot needs "
                "'pip install reactor-sdk>=1.0' (its wheel ships the native library)"
            ) from exc
        return Reactor

    def capture(
        self,
        *,
        session_id: str,
        jwt: str,
        model: str,
        prompt: str,
        prompt_command: str,
        start_command: str,
        references: Sequence[pathlib.Path],
        seconds: float,
        output: pathlib.Path,
        max_session_seconds: float,
    ) -> FrameFit | None:
        return asyncio.run(
            self._capture(
                self._load(),
                session_id=session_id,
                jwt=jwt,
                model=model,
                prompt=prompt,
                prompt_command=prompt_command,
                start_command=start_command,
                references=references,
                seconds=seconds,
                output=output,
                max_session_seconds=max_session_seconds,
            )
        )

    async def _capture(
        self,
        reactor_class,
        *,
        session_id: str,
        jwt: str,
        model: str,
        prompt: str,
        prompt_command: str,
        start_command: str,
        references: Sequence[pathlib.Path],
        seconds: float,
        output: pathlib.Path,
        max_session_seconds: float,
    ) -> FrameFit:
        frames: list[Any] = []
        wanted = max(int(seconds * self._fps), 1)
        async with reactor_class(
            model_name=model,
            jwt=jwt,
            max_session_duration_seconds=int(max_session_seconds),
        ) as reactor:
            await reactor.connect(session_id=session_id)
            track = reactor.tracks.with_kind("video").with_direction("recvonly").one()

            @track.on_frame
            def collect(frame) -> None:
                frames.append(frame)

            deadline = time.monotonic() + seconds + self._grace
            while not _is_ready(reactor) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            if references:
                image = base64.b64encode(references[0].read_bytes()).decode("ascii")
                await reactor.send_command("set_image", {"image_b64": image})
            await reactor.send_command(prompt_command, {"prompt": prompt})
            await reactor.send_command(start_command, {})
            while len(frames) < wanted and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
        if not frames:
            raise ShotError(f"Reactor session {session_id} produced no frames")
        return _encode_frames(frames[:wanted], output, fps=self._fps)


def _is_ready(reactor) -> bool:
    status = getattr(reactor, "status", None)
    return str(getattr(status, "value", status)).lower() == "ready"


class ReactorProvider:
    """Economy-mode Reactor shots: cheapest model, one session, always ended."""

    name = "reactor"

    def __init__(
        self,
        *,
        config_dir: str | pathlib.Path | None = None,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        capture: CaptureRunner | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._config = load_reactor_config(config_dir)
        self._transport = transport or UrllibTransport()
        self._env = os.environ if environ is None else environ
        self._timeout = timeout
        self._model = self._known_model(model or self._config["default_model"])
        self._capture = capture or SdkCaptureRunner()
        self._sleep = sleep or time.sleep
        self._spent_usd = 0.0

    def _known_model(self, slug: str) -> str:
        models = self._config["models"]
        if slug not in models:
            raise ShotError(
                f"{slug!r} is not in the reactor.yaml economy list "
                f"({', '.join(sorted(models))}); the provider never starts a model "
                "the budget policy does not know"
            )
        return slug

    @property
    def model(self) -> str:
        return self._model

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    def model_for(self, request: ShotRequest) -> str:
        return self._config["reference_model"] if request.references else self._model

    def estimate_usd(self, slug: str, seconds: float) -> float:
        cost = self._config["models"][slug]["cost_per_minute_usd"]
        return round(seconds / 60 * cost, 4)

    @property
    def spent_usd(self) -> float:
        """What this provider has already been billed in this process."""
        return round(self._spent_usd, 4)

    def _guard_budget(self, slug: str, seconds: float) -> float:
        estimate = self.estimate_usd(slug, seconds)
        ceiling = self._config["budget"]["max_usd_per_shot"]
        if estimate > ceiling:
            raise ShotError(
                f"{slug} for {seconds:.1f}s would cost about ${estimate:.3f}, over the "
                f"${ceiling:.2f} per-shot ceiling in reactor.yaml"
            )
        run_ceiling = self._config["budget"]["max_usd_per_run"]
        if self._spent_usd + estimate > run_ceiling:
            raise ShotError(
                f"this run has spent ${self._spent_usd:.3f} of ${run_ceiling:.2f}; "
                f"{slug} for {seconds:.1f}s would add ${estimate:.3f} and cross the "
                "max_usd_per_run ceiling in reactor.yaml"
            )
        return estimate

    def _billed_references(
        self, slug: str, references: Sequence[pathlib.Path], shot_id: str
    ) -> tuple[list[pathlib.Path], list[pathlib.Path], list[str]]:
        """`set_image` carries one image; anything past the model limit is recorded, not dropped."""
        limit = int(self._config["models"][slug]["max_references"])
        offered = list(references)
        sent = offered[:limit]
        skipped = offered[limit:]
        warnings = [
            f"{slug} accepts {limit} reference image(s) per session; "
            f"skipped {path.name} for {shot_id} (the single set_image slot is taken)"
            for path in skipped
        ]
        return sent, skipped, warnings

    def api_key(self) -> str:
        key = self._env.get(REACTOR_API_KEY_ENV)
        if not key:
            raise ShotError(
                f"No Reactor key in the environment; set {REACTOR_API_KEY_ENV} "
                "(keys never live in code or config)"
            )
        return key

    def _base_url(self) -> str:
        configured = self._env.get(REACTOR_BASE_URL_ENV) or self._config["api"]["base_url"]
        return str(configured).rstrip("/")

    def _version_headers(self) -> dict[str, str]:
        version = self._config["api"]["api_version"]
        return {"Reactor-API-Version": version} if version else {}

    def _mint_session_token(self, slug: str) -> str:
        session = self._config["session"]
        payload = {
            "expires_after": int(session["token_lifetime_seconds"]),
            "authorization_details": [
                {
                    "type": "session",
                    "resources": {"models": {"match": [slug]}},
                    "constraints": {
                        "max_sessions": session["max_sessions_per_token"],
                        "max_session_duration_seconds": int(session["max_session_seconds"]),
                    },
                }
            ],
        }
        response = self._transport.post_json(
            f"{self._base_url()}{self._config['api']['tokens_path']}",
            payload,
            timeout=self._timeout,
            headers={"Reactor-API-Key": self.api_key(), **self._version_headers()},
        )
        token = response.get("jwt")
        if not isinstance(token, str) or not token:
            raise ShotError("Reactor /tokens returned no jwt")
        return token

    def _start_session(self, slug: str, token: str) -> str:
        response = self._transport.post_json(
            f"{self._base_url()}{self._config['api']['sessions_path']}",
            {"model": {"name": slug}},
            timeout=self._timeout,
            headers={"Authorization": f"Bearer {token}", **self._version_headers()},
        )
        session_id = response.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ShotError("Reactor /sessions returned no session_id")
        return session_id

    def _start_session_with_retry(self, slug: str, token: str) -> str:
        """A 429 on session creation is free to retry: no session exists, so no GPU bills."""
        waited = 0.0
        for attempt in range(1, SESSION_ATTEMPTS + 1):
            try:
                return self._start_session(slug, token)
            except TransportError as exc:
                if not _is_rate_limit(exc):
                    raise
                if attempt == SESSION_ATTEMPTS:
                    raise _rate_limited(slug, exc, attempts=attempt) from exc
                delay = _retry_delay(exc, attempt)
                self._sleep(delay)
                waited += delay
        raise ShotError(f"Reactor refused {slug} after {waited:.0f}s of waiting")

    def _end_session(self, session_id: str, token: str) -> None:
        """End the session; a session the SDK already closed counts as ended."""
        url = f"{self._base_url()}{self._config['api']['sessions_path']}/{session_id}"
        headers = {"Authorization": f"Bearer {token}", **self._version_headers()}
        reason = {"reason": self._config["session"]["close_reason"]}
        try:
            self._transport.request_json(
                "DELETE", url, reason, timeout=self._timeout, headers=headers
            )
        except TransportError as exc:
            if _already_ended(str(exc)):
                return
            # The reason is metadata; never let it keep a GPU billing.
            try:
                self._transport.request_json(
                    "DELETE", url, None, timeout=self._timeout, headers=headers
                )
            except TransportError as retry_exc:
                if _already_ended(str(retry_exc)):
                    return
                raise

    def generate(self, request: ShotRequest) -> ShotResult:
        """Shoot one request, stepping down to the no-reference model only on lost capacity."""
        slug = self._known_model(self.model_for(request))
        try:
            return self._generate_once(slug, request, list(request.references), None)
        except ShotError as exc:
            target = self._capacity_fallback_target(slug, request.account, exc)
            if target is None:
                raise
            reason = (
                f"{slug} answered 429 with no available capacity after "
                f"{SESSION_ATTEMPTS} session attempts; switched to {target} "
                f"(${self._config['models'][target]['cost_per_minute_usd']}/min, "
                f"no reference images) so the shot is not lost"
            )
            return self._generate_once(target, request, [], reason, dropped=list(request.references))

    def _capacity_fallback_target(self, slug: str, account: AccountId, exc: Exception) -> str | None:
        """The no-reference model a capacity refusal may step down to, or None."""
        policy = self._config.get("capacity_fallback")
        if not policy or slug != policy["from"]:
            return None
        if not _capacity_shortage(str(exc), policy["phrases"]):
            return None
        if str(account) in {str(name) for name in policy.get("locked_accounts") or ()}:
            raise ShotError(
                f"{slug} answered 429 with no available capacity, and {account} keeps its "
                "reference images: stopping instead of switching to a no-reference model, "
                "because the character would change identity between shots"
            )
        target = str(policy["to"])
        cost = self._config["models"][target]["cost_per_minute_usd"]
        ceiling = min(
            float(policy["max_cost_per_minute_usd"]),
            self._config["models"][slug]["cost_per_minute_usd"],
        )
        if cost > ceiling:
            raise ShotError(
                f"{target} costs ${cost}/min, above the ${ceiling}/min a capacity fallback may "
                "never cross; stopping instead of switching to a pricier model"
            )
        return target

    def _generate_once(
        self,
        slug: str,
        request: ShotRequest,
        references: Sequence[pathlib.Path],
        fallback_reason: str | None,
        *,
        dropped: Sequence[pathlib.Path] = (),
    ) -> ShotResult:
        estimate = self._guard_budget(slug, request.duration_seconds)
        model_config = self._config["models"][slug]
        self.api_key()
        sent, skipped, warnings = self._billed_references(slug, references, request.shot_id)
        skipped = [*skipped, *dropped]
        warnings += [
            f"{slug} took over the shot without reference images; skipped {path.name} for "
            f"{request.shot_id} (a capacity switch cannot carry a scene reference)"
            for path in dropped
        ]
        prompt = _styled_prompt(request)
        # Any capture runner may write the file itself, so the directory exists first.
        request.output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            token = self._mint_session_token(slug)
            session_id = self._start_session_with_retry(slug, token)
        except TransportError as exc:
            raise _budget_or_quota_error(slug, exc) from exc
        failure: Exception | None = None
        fit: FrameFit | None = None
        try:
            fit = self._capture.capture(
                session_id=session_id,
                jwt=token,
                model=slug,
                prompt=prompt,
                prompt_command=model_config["prompt_command"],
                start_command=model_config["start_command"],
                references=sent,
                seconds=request.duration_seconds,
                output=request.output_path,
                max_session_seconds=self._config["session"]["max_session_seconds"],
            )
        except Exception as exc:
            failure = _budget_or_quota_error(slug, exc) if isinstance(exc, TransportError) else exc
        finally:
            try:
                self._end_session(session_id, token)
            except (ShotError, TransportError) as exc:
                if failure is None:
                    failure = ShotError(
                        f"Reactor session {session_id} could not be ended ({exc}); it may bill "
                        "until the token expires"
                    )
        if failure is not None:
            raise failure

        if fit is not None and fit.frames_resized:
            warnings.append(
                f"Reactor changed the frame size mid-shot ({', '.join(fit.from_sizes)} -> "
                f"{fit.to_size}); resized {fit.frames_resized} of {fit.frames} frames to keep "
                "one shot size"
            )
        self._spent_usd += estimate
        return ShotResult(
            shot_id=request.shot_id,
            path=str(request.output_path),
            provider=self.name,
            duration_seconds=request.duration_seconds,
            check=_check_shot_file(request.output_path, self.name),
            model=slug,
            estimated_usd=estimate,
            references=[str(reference) for reference in sent],
            skipped_references=[str(reference) for reference in skipped],
            fallback_reason=fallback_reason,
            warnings=warnings,
            fit=fit if fit is not None and fit.frames_resized else None,
        )


class StubShotProvider:
    """Deterministic local shots: a real H.264 clip tinted from the prompt hash."""

    name = "stub"

    def __init__(self, *, preset: str = "veryfast", size: str = "1080x1920") -> None:
        self._preset = preset
        self._size = size

    def generate(self, request: ShotRequest) -> ShotResult:
        binary = require_binary("ffmpeg")
        prompt = _styled_prompt(request)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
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
                f"testsrc2=s={self._size}:r=30:d={request.duration_seconds:.3f}",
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
            check=_check_shot_file(request.output_path, self.name),
            model=self.name,
            references=[str(reference) for reference in request.references],
        )
