"""Gemini API writer for the script stage: Gemma 4 first, Gemini Flash behind it.

The key comes from the environment only. The models of `MODEL_CHAIN` are tried in
order, moving on for 429/500/503 and for a reply that is not a JSON object: an
answer shaped wrong is the model's own miss, not a broken request, so the next
model may still get it right. A 400 or 403 stops the chain: replaying a bad
request or a bad key against another model only spends quota for the same
refusal. A retryable refusal waits a short exponential backoff (2s, then 4s).
A read timeout or a reset connection arrives without a status; it is retryable too, so
one slow model cannot end a run that the next model would have served.

When every Google model is retryable-refused and Cloudflare credentials exist,
the same prompt is sent once to Workers AI (`@cf/openai/gpt-oss-120b`) as a last
resort; that reply still faces the same script contract and account-leak gates.

Gemma 4 answers a JSON-format request with `[{...}]` now and then, so a
single-element array of one object is unwrapped before the contract ever sees
it. Anything else that is not an object (an empty array, several items, plain
text) is handed to the next model with the reason recorded.

The free tier allows roughly 16K tokens per minute, so successive calls are
spaced out; a repair attempt otherwise trips the same ceiling twice and turns a
fixable draft into a failed run.

The models think by default and may stream that thinking back as a `thought`
part ahead of the answer, so each request asks for a low level that the model
supports and the parser ignores any thought part that still arrives.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from engine.brain.reply import ScriptReply
from engine.brain.transport import (
    Transport,
    TransportError,
    UrllibTransport,
    is_retryable_error,
    redact_secrets,
)

PRIMARY_MODEL = "gemma-4-31b-it"
FALLBACK_MODEL = "gemma-4-26b-a4b-it"
FLASH_MODEL = "gemini-3.8-flash"
LAST_MODEL = "gemini-3.6-flash"
LITE_FLASH_MODEL = "gemini-3.5-flash-lite"
MODEL_CHAIN = (PRIMARY_MODEL, FALLBACK_MODEL, FLASH_MODEL, LAST_MODEL, LITE_FLASH_MODEL)
# A level the model does not support is a 400, which would end the chain there.
THINKING_LEVELS = {
    PRIMARY_MODEL: "minimal",
    FALLBACK_MODEL: "minimal",
    FLASH_MODEL: "low",
    LAST_MODEL: "medium",
    LITE_FLASH_MODEL: "low",
}
API_KEY_ENVS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_BACKOFF_SECONDS = 12.0
# A retryable refusal is answered with a short wait, not the full token window.
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0
DEFAULT_RETRY_BACKOFF_CAP = 8.0
TEMPERATURE = 0.7
SHAPE_INSTRUCTION = "Return a single JSON object {...}, never a JSON array [...]."

# The last resort when every Google model is momentarily out: a different provider.
CLOUDFLARE_MODEL = "@cf/openai/gpt-oss-120b"
CLOUDFLARE_ENDPOINT = "https://api.cloudflare.com/client/v4/accounts"
CLOUDFLARE_ACCOUNT_ENV = "CLOUDFLARE_ACCOUNT_ID"
CLOUDFLARE_TOKEN_ENV = "CLOUDFLARE_API_TOKEN"


class GeminiWriterError(RuntimeError):
    """The writer has no key, or the API refused every model it was allowed to try."""


class UnusableReply(GeminiWriterError):
    """An answer no parser could turn into a script; the next model may still write one."""


class GeminiClient:
    """Same surface as the Ollama writer, so the stage does not care which one runs."""

    name = "gemini"

    def __init__(
        self,
        *,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        timeout: float = 50.0,
        models: Sequence[str] = MODEL_CHAIN,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        retry_backoff_cap: float = DEFAULT_RETRY_BACKOFF_CAP,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not models:
            raise GeminiWriterError("the Gemini writer needs at least one model")
        self._transport = transport or UrllibTransport()
        self._env = os.environ if environ is None else environ
        self._timeout = timeout
        self._models = tuple(models)
        self._backoff = backoff_seconds
        self._retry_backoff = retry_backoff_seconds
        self._retry_backoff_cap = retry_backoff_cap
        self._sleep = sleep
        self._clock = clock
        self._last_call_at: float | None = None
        self._answered: dict[str, Any] = {}

    @property
    def model(self) -> str:
        return self._models[0]

    @property
    def candidates(self) -> tuple[str, ...]:
        return self._models

    @property
    def telemetry(self) -> dict[str, Any]:
        """What the last successful call did, for the stage metrics. Empty before one."""
        return dict(self._answered)

    def api_key(self) -> str:
        for name in API_KEY_ENVS:
            value = str(self._env.get(name) or "").strip()
            if value:
                return value
        raise GeminiWriterError(
            "No Gemini key in the environment: set GEMINI_API_KEY (or GOOGLE_API_KEY) before "
            "running --script-mode gemini; no request was sent"
        )

    def generate_json(self, prompt: str, *, seed: int = 0) -> ScriptReply:
        if not prompt.strip():
            raise GeminiWriterError("Refusing to send an empty prompt")
        key = self.api_key()
        notes: list[str] = []
        retryable_only = True
        for index, model in enumerate(self._models, start=1):
            self._respect_the_window()
            payload = {
                "contents": [
                    {"role": "user", "parts": [{"text": f"{prompt}\n\n{SHAPE_INSTRUCTION}"}]}
                ],
                "generationConfig": {
                    "temperature": TEMPERATURE,
                    "candidateCount": 1,
                    "responseMimeType": "application/json",
                    # Gemma 4 rejects thinkingBudget with a 400 and ignores
                    # includeThoughts, so the level is the only knob that works.
                    "thinkingConfig": {"thinkingLevel": THINKING_LEVELS.get(model, "low")},
                },
            }
            self._last_call_at = self._clock()
            try:
                response = self._transport.post_json(
                    f"{ENDPOINT}/{model}:generateContent",
                    payload,
                    timeout=self._timeout,
                    headers={"x-goog-api-key": key},
                )
            except (TransportError, TimeoutError, ConnectionError) as exc:
                message = redact_secrets(f"Gemini {model} failed: {exc}", key)
                if is_retryable_error(exc):
                    notes.append(message)
                    # A refused call consumed no token window; wait a short backoff instead.
                    self._last_call_at = None
                    if index < len(self._models):
                        self._sleep(self._retry_delay(index))
                        continue
                    break
                raise GeminiWriterError(redact_secrets("; ".join([*notes, message]), key)) from exc
            try:
                answer = _json_object(response, model)
            except UnusableReply as exc:
                retryable_only = False
                message = str(exc)
                notes.append(message)
                if index < len(self._models):
                    continue
                raise GeminiWriterError(redact_secrets("; ".join(notes), key)) from exc
            reply = ScriptReply(
                model=model,
                payload=answer,
                attempts=index,
                fallback_reason="; ".join(notes) or None,
                provider="gemini",
            )
            self._answered = {
                "answered_model": reply.model,
                "provider": reply.provider,
                "api_attempts": reply.attempts,
                "fallback_reason": reply.fallback_reason,
            }
            return reply
        if retryable_only and self._cloudflare_credentials() is not None:
            return self._cloudflare_reply(prompt, notes, key)
        raise GeminiWriterError(
            redact_secrets("; ".join(notes) or "the Gemini writer had no model to try", key)
        )

    def _retry_delay(self, index: int) -> float:
        if self._retry_backoff <= 0:
            return 0.0
        return min(self._retry_backoff * (2 ** (index - 1)), self._retry_backoff_cap)

    def _respect_the_window(self) -> None:
        """Wait out the remainder of the backoff since the previous call, if any."""
        if self._last_call_at is None or self._backoff <= 0:
            return
        remaining = self._backoff - (self._clock() - self._last_call_at)
        if remaining > 0:
            self._sleep(remaining)

    def _cloudflare_credentials(self) -> tuple[str, str] | None:
        account = str(self._env.get(CLOUDFLARE_ACCOUNT_ENV) or "").strip()
        token = str(self._env.get(CLOUDFLARE_TOKEN_ENV) or "").strip()
        return (account, token) if account and token else None

    def _cloudflare_reply(self, prompt: str, notes: list[str], key: str) -> ScriptReply:
        account, token = self._cloudflare_credentials() or ("", "")
        payload = {
            "model": CLOUDFLARE_MODEL,
            "messages": [{"role": "user", "content": f"{prompt}\n\n{SHAPE_INSTRUCTION}"}],
            "temperature": TEMPERATURE,
        }
        self._last_call_at = self._clock()
        try:
            response = self._transport.post_json(
                f"{CLOUDFLARE_ENDPOINT}/{account}/ai/v1/chat/completions",
                payload,
                timeout=self._timeout,
                headers={"Authorization": f"Bearer {token}"},
            )
        except (TransportError, TimeoutError, ConnectionError) as exc:
            raise GeminiWriterError(
                redact_secrets(f"Cloudflare {CLOUDFLARE_MODEL} failed: {exc}", key, token)
            ) from exc
        try:
            answer = _object_from_text(_cloudflare_text(response), CLOUDFLARE_MODEL)
        except UnusableReply as exc:
            raise GeminiWriterError(redact_secrets(str(exc), key, token)) from exc
        reply = ScriptReply(
            model=CLOUDFLARE_MODEL,
            payload=answer,
            attempts=len(self._models) + 1,
            fallback_reason="; ".join(notes) or None,
            provider="cloudflare",
        )
        self._answered = {
            "answered_model": reply.model,
            "provider": reply.provider,
            "api_attempts": reply.attempts,
            "fallback_reason": reply.fallback_reason,
        }
        return reply


def _answer_text(response: Mapping[str, Any]) -> str:
    """Every text part that is the answer, never the model's own thinking."""
    texts = []
    for candidate in response.get("candidates") or []:
        content = candidate.get("content") if isinstance(candidate, Mapping) else None
        for part in (content or {}).get("parts") or []:
            if not isinstance(part, Mapping) or part.get("thought") is True:
                continue
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
    if not texts:
        raise UnusableReply("the Gemini API returned no text for a JSON-format request")
    return "".join(texts)


_FENCE = re.compile(r"^```[A-Za-z0-9_-]*\n?(?P<body>.*?)\n?```$", re.DOTALL)


def _unfenced(text: str) -> str:
    """Drop a Markdown fence; a model asked for JSON still wraps it now and then."""
    stripped = text.strip()
    match = _FENCE.match(stripped)
    return match.group("body").strip() if match else stripped


def _shape(value: Any) -> str:
    if isinstance(value, list):
        items = f"{len(value)} item{'s' if len(value) != 1 else ''}"
        return "an empty list" if not value else f"a list of {items}"
    return f"a JSON {type(value).__name__}"


def _object_from_text(text: str, model: str) -> dict[str, Any]:
    """One script object; a single-element array is unwrapped, anything else is a miss."""
    unfenced = _unfenced(text)
    try:
        parsed = json.loads(unfenced)
    except json.JSONDecodeError as exc:
        raise UnusableReply(f"{model} did not return JSON: {unfenced[:200]!r}") from exc
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        return dict(parsed[0])
    if isinstance(parsed, dict):
        return parsed
    raise UnusableReply(f"{model} returned {_shape(parsed)}, expected a JSON object")


def _json_object(response: Mapping[str, Any], model: str) -> dict[str, Any]:
    return _object_from_text(_answer_text(response), model)


def _cloudflare_text(response: Mapping[str, Any]) -> str:
    """Read an OpenAI-compatible chat completion; also accept a bare `response` string."""
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, Mapping):
            return json.dumps(content)
    text = response.get("response")
    if isinstance(text, str) and text.strip():
        return text
    raise UnusableReply("Cloudflare returned no text for a JSON-format request")
