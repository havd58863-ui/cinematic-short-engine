"""Voice synthesis behind one interface: Gemini TTS primary, Kokoro emergency fallback.

Keys are read from the environment only — never from config files, never from
source. Kokoro cannot speak unless the caller passes owner approval, which is
how `voices.yaml`'s `emergency_fallback_only` role is enforced in code.
"""

from __future__ import annotations

import base64
import binascii
import os
import pathlib
import time
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import Field

from engine.brain.transport import Transport, TransportError, UrllibTransport, redact_secrets
from engine.config import load_voices_config
from engine.contracts import AccountId, StrictModel
from engine.edit.render import require_binary, run_media_command

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"
API_KEY_ENVS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
KOKORO_ENDPOINT_ENV = "KOKORO_BASE_URL"
# 429 is a rate answer, 500/503 say the model is momentarily unavailable: the lite model
# may still serve this text. 400/401/402/403 never will, so they stop at once.
RETRYABLE_STATUSES = frozenset({429, 500, 503})
DEFAULT_BACKOFF_SECONDS = 2.0
BACKOFF_CAP_SECONDS = 30.0


class VoiceError(RuntimeError):
    """A voice engine cannot be used as configured, or its reply is unusable."""


class VoiceRequest(StrictModel):
    account: AccountId
    text: str = Field(min_length=1, max_length=20000)
    output_path: pathlib.Path
    seconds: float | None = Field(default=None, gt=0, le=600)


class SynthesisResult(StrictModel):
    account: AccountId
    engine: str
    voice: str
    path: str
    bytes_written: int = Field(gt=0)
    model: str | None = None
    attempts: int = Field(default=1, ge=1)
    fallback_reason: str | None = None


# Only read when a transport raises without a status (a proxy page, a broken socket).
RETRYABLE_MARKERS = (
    "429",
    "resource_exhausted",
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
    "overloaded",
    "500",
    "503",
    "unavailable",
    "internal error",
    "server error",
    "try again",
)


def is_retryable_error(exc: TransportError) -> bool:
    """Whether another model may still serve this text: 429/500/503, never a bad request."""
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status in RETRYABLE_STATUSES
    lowered = str(exc).lower()
    return any(marker in lowered for marker in RETRYABLE_MARKERS)


def _decode_audio(encoded: str, source: str) -> bytes:
    try:
        audio = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VoiceError(f"{source} returned audio that is not valid base64") from exc
    if not audio:
        raise VoiceError(f"{source} returned an empty audio payload")
    return audio


def gemini_payload(text: str, *, style: str | None, voice: str) -> dict[str, Any]:
    """The request body: the narration alone in `contents`, a style hint in its own field.

    Gemini TTS reads every part it is given, so a style pasted above the narration is
    spoken on some turns: that is how words outside the script reached the audio. The
    narration part therefore holds the narration and nothing else, and the style travels
    in `systemInstruction`, which the model treats as direction rather than a line.
    """
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    if style:
        payload["systemInstruction"] = {"parts": [{"text": style}]}
    return payload


def _rejects_system_instruction(exc: TransportError) -> bool:
    """A model that does not know the style field answers 400 naming it; the words still work."""
    if getattr(exc, "status", None) != 400:
        return False
    lowered = str(exc).lower()
    return "system" in lowered and "instruction" in lowered


def _write(request: VoiceRequest, audio: bytes) -> int:
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    request.output_path.write_bytes(audio)
    return len(audio)


class GeminiTTSProvider:
    name = "gemini_tts"

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        timeout: float = 90.0,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._probe_order = list(config["engines"]["gemini_tts"]["model_probe_order"])
        self._transport = transport or UrllibTransport()
        self._env = os.environ if environ is None else environ
        self._timeout = timeout
        self._backoff = backoff_seconds
        self._sleep = sleep

    def api_key(self) -> str:
        for name in API_KEY_ENVS:
            value = self._env.get(name)
            if value:
                return value
        raise VoiceError(
            "No Gemini API key in the environment; set GEMINI_API_KEY or GOOGLE_API_KEY "
            "(keys never live in code or config)"
        )

    def candidates(self, profile: Mapping[str, Any], model: str | None) -> list[str]:
        """An explicit model is the only candidate; a locked profile model leads the probe order.

        Leading with the locked model keeps the rest of the order as the quota fallback, so a
        locked model cannot turn a 429 into a failed voice stage.
        """
        if model:
            return [str(model)]
        order = list(dict.fromkeys(str(entry) for entry in self._probe_order))
        locked = profile.get("model")
        if not locked:
            return order
        return [str(locked), *[entry for entry in order if entry != str(locked)]]

    def synthesize(
        self,
        request: VoiceRequest,
        profile: Mapping[str, Any],
        *,
        model: str | None = None,
    ) -> SynthesisResult:
        api_key = self.api_key()
        candidates = self.candidates(profile, model)
        if not candidates:
            raise VoiceError("voices.yaml has no locked TTS model; run the live probe first")
        voice = profile.get("voice_name")
        if not voice:
            raise VoiceError(
                "voices.yaml has no auditioned voice_name; the owner must approve a voice first"
            )
        notes: list[str] = []
        style = str(profile.get("style") or "").strip() or None
        for attempt, chosen_model in enumerate(candidates, start=1):
            # The key travels in the header, never the URL: a URL ends up in logs, alerts
            # and exception text, and this is exactly how live #16 printed the key.
            url = f"{GEMINI_ENDPOINT}/{chosen_model}:generateContent"
            response, failure = None, None
            for channel in ([style, None] if style else [None]):
                try:
                    response = self._transport.post_json(
                        url,
                        gemini_payload(request.text, style=channel, voice=str(voice)),
                        timeout=self._timeout,
                        headers={"x-goog-api-key": api_key},
                    )
                except TransportError as exc:
                    failure = exc
                    if channel is not None and _rejects_system_instruction(exc):
                        notes.append(
                            redact_secrets(
                                f"{chosen_model} refused the style field; the narration went alone",
                                api_key,
                            )
                        )
                        style = None
                        continue
                    break
                failure = None
                break
            if response is None:
                if failure is None:
                    raise VoiceError(f"Gemini TTS sent no request to {chosen_model}")
                message = redact_secrets(
                    f"Gemini TTS request failed on {chosen_model}: {failure}", api_key
                )
                if attempt < len(candidates) and is_retryable_error(failure):
                    notes.append(message)
                    self._sleep(self._retry_delay(attempt))
                    continue
                if notes:
                    raise VoiceError(redact_secrets("; ".join([*notes, message]), api_key)) from failure
                raise VoiceError(message) from failure
            audio = _decode_audio(_inline_audio(response), "Gemini TTS")
            return SynthesisResult(
                account=request.account,
                engine=self.name,
                voice=str(voice),
                path=str(request.output_path),
                bytes_written=_write(request, audio),
                model=chosen_model,
                attempts=attempt,
                fallback_reason=redact_secrets("; ".join(notes), api_key) or None,
            )
        raise VoiceError(
            redact_secrets("; ".join(notes), api_key) or "Gemini TTS has no candidate model"
        )

    def _retry_delay(self, attempt: int) -> float:
        """A short, growing wait: the lite model is a different model, not a new quota."""
        return min(self._backoff * attempt, BACKOFF_CAP_SECONDS)


def _inline_audio(response: Mapping[str, Any]) -> str:
    for candidate in response.get("candidates") or []:
        content = candidate.get("content") if isinstance(candidate, Mapping) else None
        for part in (content or {}).get("parts") or []:
            if not isinstance(part, Mapping):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, Mapping) and inline.get("data"):
                return str(inline["data"])
    raise VoiceError("Gemini TTS response carried no inline audio")


class KokoroProvider:
    name = "kokoro"

    def __init__(
        self,
        *,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        approved: bool = False,
        timeout: float = 90.0,
    ) -> None:
        self._transport = transport or UrllibTransport()
        self._env = os.environ if environ is None else environ
        self._approved = approved
        self._timeout = timeout

    def synthesize(
        self,
        request: VoiceRequest,
        profile: Mapping[str, Any],
        *,
        reason: str | None = None,
    ) -> SynthesisResult:
        if not self._approved:
            raise VoiceError(
                "Kokoro is emergency_fallback_only; it needs explicit owner approval before it "
                "may speak"
            )
        base_url = self._env.get(KOKORO_ENDPOINT_ENV)
        if not base_url:
            raise VoiceError(f"{KOKORO_ENDPOINT_ENV} is not set; there is no Kokoro server to call")
        fallback = profile["fallback"]
        payload = {
            "text": request.text,
            "voice": fallback["voice_name"],
            "speed": fallback["speed"],
        }
        try:
            response = self._transport.post_json(
                f"{base_url.rstrip('/')}/synthesize", payload, timeout=self._timeout
            )
        except TransportError as exc:
            raise VoiceError(f"Kokoro request failed: {exc}") from exc
        encoded = response.get("audio_base64")
        if not isinstance(encoded, str) or not encoded:
            raise VoiceError("Kokoro response carried no audio_base64")
        audio = _decode_audio(encoded, "Kokoro")
        return SynthesisResult(
            account=request.account,
            engine=self.name,
            voice=str(fallback["voice_name"]),
            path=str(request.output_path),
            bytes_written=_write(request, audio),
            fallback_reason=reason,
        )


class StubTTSProvider:
    """Offline voice: a real, deterministic tone of the requested length."""

    name = "stub"

    def __init__(self, *, ffmpeg: str | None = None) -> None:
        self._ffmpeg = ffmpeg

    def synthesize(
        self,
        request: VoiceRequest,
        profile: Mapping[str, Any] | None = None,
        *,
        model: str | None = None,
    ) -> SynthesisResult:
        binary = self._ffmpeg or require_binary("ffmpeg")
        seconds = request.seconds or 5.0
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
                f"sine=frequency=220:sample_rate=48000:duration={seconds:.3f}",
                "-af",
                "volume=-20dB",
                # No strict -t: the source already ends on its own, and a second cap could
                # shave the final sample of a real performance in a future provider.
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(request.output_path),
            ]
        )
        written = request.output_path.stat().st_size
        if written == 0:
            raise VoiceError("Stub voice produced an empty file")
        return SynthesisResult(
            account=request.account,
            engine=self.name,
            voice="stub-tone",
            path=str(request.output_path),
            bytes_written=written,
        )


class VoiceSynthesizer:
    """One entry point for the voice stage; the fallback is announced, never silent."""

    def __init__(
        self,
        *,
        config_dir: str | pathlib.Path | None = None,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        allow_fallback: bool = False,
        offline: bool = False,
        timeout: float = 90.0,
    ) -> None:
        self.config = load_voices_config(config_dir)
        self._allow_fallback = allow_fallback
        self._offline = offline
        self._gemini = GeminiTTSProvider(
            self.config, transport=transport, environ=environ, timeout=timeout
        )
        self._kokoro = KokoroProvider(
            transport=transport, environ=environ, approved=allow_fallback, timeout=timeout
        )
        self._stub = StubTTSProvider()

    def synthesize(
        self, request: VoiceRequest, *, model: str | None = None
    ) -> SynthesisResult:
        if self._offline:
            return self._stub.synthesize(request)
        profile = self.config["accounts"][request.account.value]
        try:
            return self._gemini.synthesize(request, profile, model=model)
        except VoiceError as exc:
            if not self._allow_fallback:
                raise VoiceError(
                    f"gemini_tts failed ({exc}); the Kokoro fallback needs owner approval"
                ) from exc
            return self._kokoro.synthesize(request, profile, reason=str(exc))
