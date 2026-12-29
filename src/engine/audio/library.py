"""Licensed background audio: search a free catalogue, prove the licence, keep the file.

Nothing in this module synthesises sound. A bed or a cue is downloaded from a free
catalogue (Openverse, Jamendo, Freesound), its licence is normalised and checked
against `config/audio_assets.yaml`, and only then does it become an `AudioAsset`
that the renderer may mix. An offline run, a missing key or a catalogue that answers
nothing returns a `skipped` selection with a written reason — never a cheap tone.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from engine.brain.transport import Transport, TransportError, UrllibTransport
from engine.config import LICENSE_CODES, find_config_dir, load_audio_assets_config
from engine.contracts import StrictModel
from engine.edit.render import MediaError, require_binary

MIN_ASSET_BYTES = 2048
AUDIO_SUFFIXES = (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".aac", ".opus")
USER_AGENT = "cinematic-short-engine/0.1 (licensed audio picker)"

_LICENSE_ALIASES: dict[str, str] = {
    "cc0": "cc0",
    "cc 0": "cc0",
    "cc-zero": "cc0",
    "creative commons 0": "cc0",
    "pdm": "pdm",
    "public domain": "pdm",
    "publicdomain": "pdm",
    "by": "by",
    "attribution": "by",
    "by-sa": "by-sa",
    "attribution share alike": "by-sa",
    "attribution-sharealike": "by-sa",
    "by-nd": "by-nd",
    "attribution no derivatives": "by-nd",
    "attribution-nd": "by-nd",
    "by-nc": "by-nc",
    "attribution noncommercial": "by-nc",
    "by-nc-sa": "by-nc-sa",
    "attribution noncommercial share alike": "by-nc-sa",
    "by-nc-nd": "by-nc-nd",
    "attribution noncommercial no derivatives": "by-nc-nd",
    "sampling+": "sampling+",
}


class AssetError(RuntimeError):
    """A catalogue asset cannot be used: no key, no file, or no readable audio."""


def normalise_license(raw: str) -> str:
    """Reduce the licence spellings catalogues use to one code from the policy file."""
    text = re.sub(r"\s+", " ", str(raw or "").strip().lower())
    if not text:
        return ""
    key = re.sub(r"[^a-z0-9+ ]+", " ", text.replace("_", " ").replace("/", " "))
    key = re.sub(r"\s+", " ", key).strip()
    # "by-sa" survives the punctuation strip as "by sa"; match a bare code first.
    compact = key.replace(" ", "-")
    for code in LICENSE_CODES:
        if compact == code:
            return code
    if key in _LICENSE_ALIASES:
        return _LICENSE_ALIASES[key]
    if "noncommercial" in key or re.search(r"\bnc\b", key):
        return "by-nc-sa" if "share" in key else "by-nc"
    if "no derivatives" in key or re.search(r"\bnd\b", key):
        return "by-nd"
    if "share alike" in key or "sharealike" in key:
        return "by-sa"
    if "attribution" in key:
        return "by"
    return key


def license_from_url(url: str) -> str:
    match = re.search(r"/licenses/([a-z0-9+\-]+)/", str(url or "").lower())
    return normalise_license(match.group(1)) if match else ""


@dataclass(frozen=True)
class Candidate:
    title: str
    creator: str
    license_raw: str
    license_url: str | None
    url: str | None
    source_url: str


class AudioAsset(StrictModel):
    kind: str = Field(pattern="^(music|sfx)$")
    path: str
    title: str
    creator: str
    license: str
    provider: str
    source_url: str
    query: str
    duration_seconds: float = Field(gt=0)
    license_url: str | None = None


class AssetSelection(StrictModel):
    kind: str = Field(pattern="^(music|sfx)$")
    status: str = Field(pattern="^(selected|skipped)$")
    reason: str | None = None
    asset: AudioAsset | None = None


def probe_audio(path: pathlib.Path, *, ffprobe: str | None = None) -> float:
    """The file's real duration, and proof that it carries a decodable audio stream."""
    binary = ffprobe or require_binary("ffprobe")
    completed = subprocess.run(
        [
            binary,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise MediaError(f"ffprobe could not read {path}: {completed.stderr.strip()[:200]}")
    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned non-JSON for {path}") from exc
    streams = payload.get("streams") or []
    if not any(stream.get("codec_type") == "audio" for stream in streams):
        raise MediaError(f"{path} has no audio stream")
    duration = payload.get("format", {}).get("duration")
    if duration is None:
        duration = next(
            (stream.get("duration") for stream in streams if stream.get("codec_type") == "audio"),
            None,
        )
    try:
        seconds = float(duration)
    except (TypeError, ValueError) as exc:
        raise MediaError(f"{path} reports no usable duration") from exc
    if seconds <= 0:
        raise MediaError(f"{path} reports a non-positive duration")
    return round(seconds, 3)


def _slug(text: str, *, limit: int = 48) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:limit] or "asset"


class LicensedAudioLibrary:
    """Search, licence-check and store free audio; every failure names itself."""

    def __init__(
        self,
        *,
        config_dir: str | pathlib.Path | None = None,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
        offline: bool = True,
    ) -> None:
        self._root = find_config_dir(config_dir)
        self.config = load_audio_assets_config(self._root)
        self._transport = transport or UrllibTransport()
        self._env = os.environ if environ is None else environ
        self._offline = offline

    @property
    def allowed_licenses(self) -> tuple[str, ...]:
        return tuple(self.config["licenses"]["allow"])

    def _provider(self, name: str) -> dict[str, Any]:
        return dict(self.config["providers"][name])

    def fetch(
        self,
        *,
        kind: str,
        query: str,
        destination_dir: str | pathlib.Path,
        min_seconds: float = 0.0,
    ) -> AssetSelection:
        """The first licensed asset that downloads and probes, or why nothing qualified."""
        if self._offline:
            return AssetSelection(
                kind=kind,
                status="skipped",
                reason="offline run: licensed music/SFX is never generated and never fetched",
            )
        allow = set(self.allowed_licenses)
        reasons: list[str] = []
        providers = self.config[kind]["providers"]
        destination = pathlib.Path(destination_dir)
        for provider in providers:
            try:
                candidates = self._search(provider, kind, query)
            except (AssetError, TransportError) as exc:
                reasons.append(f"{provider}: {exc}")
                continue
            for candidate in candidates:
                code = normalise_license(candidate.license_raw) or license_from_url(
                    candidate.license_url or ""
                )
                if code not in allow:
                    reasons.append(
                        f"{provider}: skipped {candidate.title!r} "
                        f"({code or 'unknown'} licence is not allowed for commercial use)"
                    )
                    continue
                if not candidate.url:
                    reasons.append(f"{provider}: {candidate.title!r} has no downloadable file")
                    continue
                try:
                    asset = self._store(
                        candidate,
                        kind=kind,
                        query=query,
                        code=code,
                        destination=destination,
                        min_seconds=min_seconds,
                    )
                except (AssetError, MediaError, TransportError) as exc:
                    reasons.append(f"{provider}: {candidate.title!r} {exc}")
                    continue
                return AssetSelection(kind=kind, status="selected", asset=asset)
        return AssetSelection(
            kind=kind,
            status="skipped",
            reason="; ".join(reasons[-4:]) or "no catalogue returned a licensed asset",
        )

    def _search(self, provider: str, kind: str, query: str) -> list[Candidate]:
        if provider == "openverse":
            return self._openverse(query, kind)
        if provider == "jamendo":
            return self._jamendo(query)
        if provider == "freesound":
            return self._freesound(query)
        raise AssetError(f"unknown audio provider {provider!r}")

    def _search_json(self, provider: str, url: str) -> Mapping[str, Any]:
        config = self._provider(provider)
        timeout = float(config.get("timeout_seconds") or 30)
        payload = self._transport.request_json(
            "GET", url, timeout=timeout, headers={"User-Agent": USER_AGENT}
        )
        return payload

    def _openverse(self, query: str, kind: str) -> list[Candidate]:
        config = self._provider("openverse")
        params = {
            "q": query,
            "license": ",".join(self.allowed_licenses),
            "page_size": str(int(config.get("page_size") or 5)),
        }
        payload = self._search_json(
            "openverse", f"{config['base_url']}/audio/?{urllib.parse.urlencode(params)}"
        )
        results = payload.get("results") or []
        return [
            Candidate(
                title=str(entry.get("title") or "untitled"),
                creator=str(entry.get("creator") or "unknown"),
                license_raw=str(entry.get("license") or ""),
                license_url=entry.get("license_url"),
                url=entry.get("url"),
                source_url=str(entry.get("foreign_landing_url") or entry.get("url") or ""),
            )
            for entry in results
            if isinstance(entry, Mapping)
        ]

    def _credential(self, provider: str, env_name: str) -> str:
        value = self._env.get(env_name)
        if not value:
            raise AssetError(
                f"{env_name} is not set; {provider} cannot be searched (keys live in the "
                "environment, never in config)"
            )
        return str(value)

    def _jamendo(self, query: str) -> list[Candidate]:
        config = self._provider("jamendo")
        key = self._credential("jamendo", str(config["client_id_env"]))
        params = {
            "client_id": key,
            "format": "json",
            "limit": "5",
            "search": query,
            "audioformat": "mp32",
            "include": "licenses",
        }
        payload = self._search_json(
            "jamendo", f"{config['base_url']}/tracks/?{urllib.parse.urlencode(params)}"
        )
        results = payload.get("results") or []
        return [
            Candidate(
                title=str(entry.get("name") or "untitled"),
                creator=str(entry.get("artist_name") or "unknown"),
                license_raw=str(entry.get("license_ccurl") or ""),
                license_url=entry.get("license_ccurl"),
                url=entry.get("audiodownload") or entry.get("audio"),
                source_url=str(entry.get("shareurl") or entry.get("audiodownload") or ""),
            )
            for entry in results
            if isinstance(entry, Mapping)
        ]

    def _freesound(self, query: str) -> list[Candidate]:
        config = self._provider("freesound")
        token = self._credential("freesound", str(config["token_env"]))
        params = {
            "query": query,
            "fields": "id,name,username,license,previews,url",
            "page_size": "5",
            "token": token,
        }
        payload = self._search_json(
            "freesound", f"{config['base_url']}/search/text/?{urllib.parse.urlencode(params)}"
        )
        results = payload.get("results") or []
        candidates: list[Candidate] = []
        for entry in results:
            if not isinstance(entry, Mapping):
                continue
            previews = entry.get("previews") or {}
            candidates.append(
                Candidate(
                    title=str(entry.get("name") or "untitled"),
                    creator=str(entry.get("username") or "unknown"),
                    license_raw=str(entry.get("license") or ""),
                    license_url=None,
                    url=previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3"),
                    source_url=str(entry.get("url") or ""),
                )
            )
        return candidates

    def _store(
        self,
        candidate: Candidate,
        *,
        kind: str,
        query: str,
        code: str,
        destination: pathlib.Path,
        min_seconds: float,
    ) -> AudioAsset:
        assert candidate.url is not None
        timeout = float(
            self._provider("openverse").get("timeout_seconds") or 30
        )
        raw = self._transport.request_bytes(
            "GET", candidate.url, timeout=timeout, headers={"User-Agent": USER_AGENT}
        )
        if len(raw) < MIN_ASSET_BYTES:
            raise AssetError(f"download returned {len(raw)} bytes, too small to be audio")
        suffix = pathlib.Path(urllib.parse.urlparse(candidate.url).path).suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            suffix = ".mp3"
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"{kind}-{_slug(candidate.title)}{suffix}"
        path.write_bytes(raw)
        try:
            seconds = probe_audio(path)
        except MediaError:
            path.unlink(missing_ok=True)
            raise
        if seconds < min_seconds:
            path.unlink(missing_ok=True)
            raise AssetError(
                f"is {seconds:.1f}s, shorter than the {min_seconds:.0f}s this bed needs"
            )
        return AudioAsset(
            kind=kind,
            path=str(path),
            title=candidate.title,
            creator=candidate.creator,
            license=code,
            license_url=candidate.license_url,
            provider=str(candidate.url).split("/")[2],
            source_url=candidate.source_url,
            query=query,
            duration_seconds=seconds,
        )
