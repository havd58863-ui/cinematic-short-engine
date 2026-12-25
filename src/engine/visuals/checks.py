"""Cheap, honest checks on a generated shot file.

A shot that is missing, tiny, unreadable, the wrong shape, black, or a flat
single colour is rejected by name — the same rule the rest of the engine
follows: nothing passes because it exists.
"""

from __future__ import annotations

import math
import pathlib
import statistics
import subprocess

from pydantic import Field

from engine.contracts import StrictModel
from engine.edit.render import MediaError, require_binary
from engine.qa.gates import probe_media

THUMBNAIL_SIZE = 32
MIN_BYTES = 1024
MIN_MEAN_LUMA = 24.0
MAX_BLACK_STDDEV = 16.0
MIN_STDDEV = 2.0


class ShotCheck(StrictModel):
    ok: bool
    path: str
    bytes: int = Field(default=0, ge=0)
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    mean_luma: float | None = None
    luma_stddev: float | None = None
    issues: list[str] = Field(default_factory=list)


def _luma_stats(
    path: pathlib.Path,
    *,
    seek_seconds: float,
    size: int = THUMBNAIL_SIZE,
    ffmpeg: str | None = None,
) -> tuple[float, float]:
    binary = ffmpeg or require_binary("ffmpeg")
    completed = subprocess.run(
        [
            binary,
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{max(seek_seconds, 0.0):.3f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={size}:{size}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        raise MediaError(f"Could not sample a frame from {path}")
    values = list(completed.stdout)
    mean = statistics.fmean(values)
    variance = statistics.fmean((value - mean) ** 2 for value in values)
    return mean, math.sqrt(variance)


def check_shot(
    path: str | pathlib.Path,
    *,
    min_width: int = 1080,
    min_height: int = 1920,
    min_mean_luma: float = MIN_MEAN_LUMA,
    max_black_stddev: float = MAX_BLACK_STDDEV,
    min_stddev: float = MIN_STDDEV,
    ffmpeg: str | None = None,
) -> ShotCheck:
    """Sample the middle frame and name every reason the shot is unusable."""
    media = pathlib.Path(path)
    if not media.is_file():
        return ShotCheck(ok=False, path=str(media), issues=["file is missing"])

    size = media.stat().st_size
    if size < MIN_BYTES:
        return ShotCheck(
            ok=False, path=str(media), bytes=size, issues=[f"file is empty ({size} bytes)"]
        )

    try:
        probe = probe_media(media)
    except MediaError as exc:
        return ShotCheck(
            ok=False, path=str(media), bytes=size, issues=[f"media is unreadable: {exc}"]
        )

    issues: list[str] = []
    if probe.width < min_width or probe.height < min_height:
        issues.append(
            f"resolution {probe.width}x{probe.height} is below {min_width}x{min_height}"
        )
    if probe.duration_seconds <= 0:
        issues.append("duration is zero")

    mean_luma = stddev = None
    if probe.duration_seconds > 0:
        mean_luma, stddev = _luma_stats(
            media, seek_seconds=probe.duration_seconds / 2, ffmpeg=ffmpeg
        )
        if mean_luma < min_mean_luma and stddev < max_black_stddev:
            issues.append(f"frame is black (mean luma {mean_luma:.1f} < {min_mean_luma})")
        elif stddev < min_stddev:
            issues.append(f"frame is flat or empty (luma stddev {stddev:.2f} < {min_stddev})")

    return ShotCheck(
        ok=not issues,
        path=str(media),
        bytes=size,
        width=probe.width,
        height=probe.height,
        duration_seconds=probe.duration_seconds,
        mean_luma=round(mean_luma, 2) if mean_luma is not None else None,
        luma_stddev=round(stddev, 2) if stddev is not None else None,
        issues=issues,
    )
