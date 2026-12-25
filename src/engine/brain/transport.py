"""HTTP seam for model and voice calls, so tests never need a live server.

Only stdlib is used: the transport is deliberately small, and every failure is
a typed `TransportError` that callers may retry under their own bound.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol


class TransportError(RuntimeError):
    """A network call failed; callers decide whether to retry."""


class Transport(Protocol):
    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]: ...


class UrllibTransport:
    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransportError(f"POST {url} failed: {exc}") from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TransportError(f"POST {url} returned non-JSON: {raw[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise TransportError(f"POST {url} returned {type(parsed).__name__}, expected an object")
        return parsed
