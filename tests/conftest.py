"""Shared media fixtures: real FFmpeg jobs, skipped when the binary is absent."""

from __future__ import annotations

import pathlib
import shutil
from collections.abc import Callable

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
    def _make(target: pathlib.Path, seconds: float, *, silent: bool = False) -> pathlib.Path:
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
