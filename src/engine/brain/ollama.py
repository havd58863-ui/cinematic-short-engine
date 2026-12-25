"""Ollama client bound to config/models.yaml.

The model is the digest-pinned writer from `load_models_config()`; the timeout
and the retry budget come from the same file (or the constructor for tests).
A reply that is not JSON, names another model, or reports a digest other than
the pinned one is refused — never silently accepted.
"""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Mapping
from typing import Any

from pydantic import Field

from engine.brain.transport import Transport, TransportError, UrllibTransport
from engine.config import load_models_config
from engine.contracts import StrictModel

DEFAULT_BASE_URL = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    """Ollama was unreachable, out of retries, or answered outside the contract."""


class OllamaReply(StrictModel):
    model: str
    payload: dict[str, Any]
    attempts: int = Field(ge=1)


class OllamaClient:
    def __init__(
        self,
        *,
        config_dir: str | pathlib.Path | None = None,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        if timeout <= 0:
            raise OllamaError("timeout must be positive")
        self._config = load_models_config(config_dir)
        self._transport = transport or UrllibTransport()
        env = os.environ if environ is None else environ
        base_url = env.get(self._config["base_url_env"]) or DEFAULT_BASE_URL
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._attempts_allowed = 1 + int(self._config["generation"]["max_retries"])

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model(self) -> str:
        return str(self._config["selected"]["writer"])

    @property
    def api_model(self) -> str:
        """The name Ollama serves; the digest suffix is a lock, not part of the tag."""
        return self.model.split("@", 1)[0]

    @property
    def pinned_digest(self) -> str | None:
        _, _, digest = self.model.partition("@")
        return digest or None

    @property
    def attempts_allowed(self) -> int:
        return self._attempts_allowed

    def generate_json(self, prompt: str, *, seed: int = 0) -> OllamaReply:
        if not prompt.strip():
            raise OllamaError("Refusing to send an empty prompt")
        generation = self._config["generation"]
        payload = {
            "model": self.api_model,
            "prompt": prompt,
            "stream": False,
            "format": generation["format"],
            "options": {"temperature": generation["temperature"], "seed": seed},
        }
        url = f"{self._base_url}/api/generate"
        last_error: Exception | None = None
        for attempt in range(1, self._attempts_allowed + 1):
            try:
                response = self._transport.post_json(url, payload, timeout=self._timeout)
            except TransportError as exc:
                last_error = exc
                continue
            return OllamaReply(
                model=self._verify_model(response),
                payload=self._json_payload(response),
                attempts=attempt,
            )
        raise OllamaError(
            f"Ollama at {self._base_url} failed after {self._attempts_allowed} attempts: {last_error}"
        )

    def _verify_model(self, response: Mapping[str, Any]) -> str:
        reported = str(response.get("model", self.api_model))
        if reported.split("@", 1)[0] != self.api_model:
            raise OllamaError(
                f"Ollama answered with {reported!r} but models.yaml selects {self.api_model!r}"
            )
        digest = response.get("digest")
        if digest and self.pinned_digest and digest != self.pinned_digest:
            raise OllamaError(
                f"Ollama served {reported!r} with digest {digest}, but models.yaml pins "
                f"{self.pinned_digest}"
            )
        return reported

    def _json_payload(self, response: Mapping[str, Any]) -> dict[str, Any]:
        text = response.get("response")
        if not isinstance(text, str) or not text.strip():
            raise OllamaError("Ollama returned no text for a JSON-format request")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama did not return JSON: {text[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise OllamaError(f"Ollama returned {type(parsed).__name__}, expected a JSON object")
        return parsed
