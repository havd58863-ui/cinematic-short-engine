"""HTTP seam for model and voice calls, so tests never need a live server.

Only stdlib is used: the transport is deliberately small, and every failure is
a typed `TransportError` that callers may retry under their own bound.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol

MASK = "***"
# A key in a query string is a leak the moment the URL reaches a log or an alert, so the
# seam hides both shapes: `?key=...` and an `x-goog-api-key` header echoed back.
_KEY_QUERY = re.compile(r"(?i)\b(key|api_key|apikey)=[^&\s\"'<>]+")
_KEY_HEADER = re.compile(r"(?i)(x-goog-api-key)([\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+")


def redact_secrets(text: str, *secrets: str | None) -> str:
    """Hide credential values before a message reaches a log, an alert or an exception.

    The literal values a caller holds are replaced first, because an API may echo the key
    in a body the pattern rules would not recognise; the patterns then catch a key a
    caller put in a URL or a header that never passed through here.
    """
    redacted = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            redacted = redacted.replace(secret, MASK)
    redacted = _KEY_QUERY.sub(rf"\1={MASK}", redacted)
    return _KEY_HEADER.sub(rf"\1\2{MASK}", redacted)


class TransportError(RuntimeError):
    """A network call failed; callers decide whether to retry."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.retry_after = retry_after


# 429 is a rate answer, 500/503 say the model is momentarily unavailable: another model
# may still serve this request. 400/401/402/403 never will, so they stop at once.
RETRYABLE_STATUSES = frozenset({429, 500, 503})
# Read only when a transport raises without a status: a read timeout, a reset socket or a
# proxy page carries no HTTP code, yet the next model may still answer.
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
    "timed out",
    "timeout",
    "read operation timed out",
    "connection reset",
    "connection aborted",
    "connection refused",
    "connection error",
    "broken pipe",
    "remote end closed",
    "eof occurred",
    "temporary failure in name resolution",
    "network is unreachable",
    "no route to host",
)


def is_retryable_error(exc: BaseException) -> bool:
    """Whether another model may still serve this request.

    A status, when present, is authoritative: a 400 whose body mentions a timeout is
    still a bad request. Without a status, a timeout or a broken connection is retryable.
    """
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status in RETRYABLE_STATUSES
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    lowered = str(exc).lower()
    return any(marker in lowered for marker in RETRYABLE_MARKERS)


class Transport(Protocol):
    def request_json(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]: ...

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]: ...

    def request_bytes(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | bytes | None = None,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> bytes: ...


def _http_detail(error: urllib.error.HTTPError) -> str:
    """The body of a failed response, which is where the API explains itself."""
    try:
        return error.read()[:4000].decode("utf-8", "replace").strip() or "(empty body)"
    except Exception:  # noqa: BLE001 - a body we cannot read must not mask the status
        return "(unreadable body)"


def _retry_after_seconds(raw: str | None) -> float | None:
    """`Retry-After` in seconds; an HTTP-date is left to the caller's own backoff."""
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


class UrllibTransport:
    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        return self.request_json("POST", url, payload, timeout=timeout, headers=headers)

    def request_json(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        raw = self.request_bytes(method, url, payload, timeout=timeout, headers=headers).decode(
            "utf-8", "replace"
        )
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TransportError(redact_secrets(f"{method} {url} returned non-JSON: {raw[:200]!r}")) from exc
        if not isinstance(parsed, dict):
            raise TransportError(
                redact_secrets(f"{method} {url} returned {type(parsed).__name__}, expected an object")
            )
        return parsed

    def request_bytes(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | bytes | None = None,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> bytes:
        """Bytes pass through untouched, which is how a multipart body is sent."""
        if payload is None or isinstance(payload, bytes):
            body = payload
        else:
            body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method=method,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = _http_detail(exc)
            raise TransportError(
                redact_secrets(f"{method} {url} failed: HTTP {exc.code} {exc.reason}: {detail[:400]}"),
                status=exc.code,
                body=detail,
                retry_after=_retry_after_seconds(
                    exc.headers.get("Retry-After") if exc.headers else None
                ),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransportError(redact_secrets(f"{method} {url} failed: {exc}")) from exc
