"""Shared media fixtures: real FFmpeg jobs, skipped when the binary is absent."""

from __future__ import annotations

import json
import pathlib
import shutil
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from engine.edit.render import run_media_command


@pytest.fixture(scope="session")
def ffmpeg_binary() -> str:
    binary = shutil.which("ffmpeg")
    if binary is None:
        pytest.skip("ffmpeg is not installed")
    return binary


@pytest.fixture()
def make_tone(ffmpeg_binary: str) -> Callable[..., pathlib.Path]:
    def _make(
        target: pathlib.Path,
        seconds: float,
        *,
        silent: bool = False,
        gain_db: float = 0.0,
    ) -> pathlib.Path:
        if silent:
            source = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        else:
            source = [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=220:sample_rate=48000:duration={seconds:.3f}",
            ]
        run_media_command(
            [
                ffmpeg_binary,
                "-hide_banner",
                "-nostdin",
                "-y",
                *source,
                "-af",
                f"volume={gain_db}dB",
                "-t",
                f"{seconds:.3f}",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(target),
            ]
        )
        return target

    return _make


@pytest.fixture()
def make_video(ffmpeg_binary: str) -> Callable[..., pathlib.Path]:
    def _make(
        target: pathlib.Path,
        *,
        color: str = "0x12405A",
        size: str = "1080x1920",
        seconds: float = 2.0,
        fps: int = 30,
        silent: bool = False,
        normalise: bool = True,
    ) -> pathlib.Path:
        if silent:
            audio = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        else:
            audio = ["-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000"]
        filters = ["-af", "loudnorm=I=-14:TP=-1:LRA=11,aresample=48000"] if normalise else []
        run_media_command(
            [
                ffmpeg_binary,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s={size}:r={fps}:d={seconds:.3f}",
                *audio,
                *filters,
                "-t",
                f"{seconds:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(target),
            ]
        )
        return target

    return _make


@pytest.fixture()
def make_image(ffmpeg_binary: str) -> Callable[..., pathlib.Path]:
    def _make(target: pathlib.Path, *, size: str = "1920x1080") -> pathlib.Path:
        run_media_command(
            [
                ffmpeg_binary,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s={size}:r=30",
                "-frames:v",
                "1",
                str(target),
            ]
        )
        return target

    return _make


@pytest.fixture()
def make_clip(ffmpeg_binary: str) -> Callable[..., pathlib.Path]:
    def _make(
        target: pathlib.Path,
        *,
        size: str = "1080x1920",
        seconds: float = 3.0,
        fps: int = 30,
    ) -> pathlib.Path:
        run_media_command(
            [
                ffmpeg_binary,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s={size}:r={fps}:d={seconds:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(target),
            ]
        )
        return target

    return _make


class StubTransport:
    """Queued replies and recorded calls: the offline stand-in for every provider."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "method": method,
                "url": url,
                "payload": payload,
                "timeout": timeout,
                "headers": headers,
            }
        )
        if not self._responses:
            raise AssertionError("StubTransport ran out of queued responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def request_bytes(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | bytes | None = None,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> bytes:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "payload": payload,
                "timeout": timeout,
                "headers": headers,
            }
        )
        if not self._responses:
            raise AssertionError("StubTransport ran out of queued responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, bytes):
            return item
        return json.dumps(item).encode("utf-8")


@pytest.fixture()
def stub_transport() -> Callable[..., StubTransport]:
    def _make(responses: list[Any]) -> StubTransport:
        return StubTransport(responses)

    return _make
