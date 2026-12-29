"""Automated quality gates for a rendered vertical master.

Every threshold comes from config/quality_gates.yaml. A gate never warns and
continues: a violation is a named failure with expected and actual values.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
from typing import Any

from pydantic import Field

from engine.config import load_quality_gates_config
from engine.contracts import StrictModel
from engine.edit.render import MediaError, require_binary, run_media_command

_BLACK_RE = re.compile(r"black_start:([\d.]+) black_end:([\d.]+)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([\d.]+)")
_LOUDNESS_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}")


class MediaProbe(StrictModel):
    width: int
    height: int
    fps: float
    duration_seconds: float
    video_codec: str | None = None
    audio_codec: str | None = None
    audio_channels: int | None = None
    audio_sample_rate: int | None = None


class Loudness(StrictModel):
    integrated_lufs: float
    true_peak_dbtp: float


class QualityCheck(StrictModel):
    name: str = Field(min_length=1)
    ok: bool
    expected: str
    actual: str


class QualityReport(StrictModel):
    ok: bool
    checks: list[QualityCheck] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    probe: MediaProbe | None = None
    loudness: Loudness | None = None


def _fraction(value: str) -> float:
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        if float(denominator) == 0:
            return 0.0
        return float(numerator) / float(denominator)
    return float(value)


def probe_media(path: str | pathlib.Path, *, ffprobe: str | None = None) -> MediaProbe:
    binary = ffprobe or require_binary("ffprobe")
    stdout = _probe_json(binary, pathlib.Path(path))
    streams = stdout.get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    if video is None:
        raise MediaError(f"{path} has no video stream")
    duration = stdout.get("format", {}).get("duration")
    if duration is None and audio is not None:
        duration = audio.get("duration")
    return MediaProbe(
        width=int(video["width"]),
        height=int(video["height"]),
        fps=round(_fraction(video.get("r_frame_rate", "0/1")), 3),
        duration_seconds=round(float(duration), 3) if duration else 0.0,
        video_codec=video.get("codec_name"),
        audio_codec=audio.get("codec_name") if audio else None,
        audio_channels=int(audio["channels"]) if audio and audio.get("channels") else None,
        audio_sample_rate=int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
    )


def _probe_json(binary: str, path: pathlib.Path) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [
                binary,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise MediaError(f"Missing binary: {binary}") from exc
    if completed.returncode != 0:
        raise MediaError(f"ffprobe failed on {path}: {completed.stderr.strip()[-400:]}")
    return json.loads(completed.stdout or "{}")


def detect_black_spans(
    path: str | pathlib.Path, *, min_duration: float = 0.1, ffmpeg: str | None = None
) -> list[tuple[float, float]]:
    binary = ffmpeg or require_binary("ffmpeg")
    stderr = run_media_command(
        [
            binary,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"blackdetect=d={min_duration}:pix_th=0.10",
            "-f",
            "null",
            "-",
        ]
    )
    return [(float(start), float(end)) for start, end in _BLACK_RE.findall(stderr)]


def detect_silence_spans(
    path: str | pathlib.Path,
    *,
    min_duration: float = 0.5,
    noise_db: int = -50,
    ffmpeg: str | None = None,
) -> list[tuple[float, float]]:
    binary = ffmpeg or require_binary("ffmpeg")
    stderr = run_media_command(
        [
            binary,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vn",
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_duration}",
            "-f",
            "null",
            "-",
        ]
    )
    spans: list[tuple[float, float]] = []
    pending: float | None = None
    for line in stderr.splitlines():
        start = _SILENCE_START_RE.search(line)
        if start:
            pending = max(float(start.group(1)), 0.0)
            continue
        end = _SILENCE_END_RE.search(line)
        if end and pending is not None:
            spans.append((pending, float(end.group(1))))
            pending = None
    if pending is not None:
        spans.append((pending, probe_media(path).duration_seconds))
    return spans


def measure_loudness(path: str | pathlib.Path, *, ffmpeg: str | None = None) -> Loudness:
    binary = ffmpeg or require_binary("ffmpeg")
    stderr = run_media_command(
        [
            binary,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "loudnorm=print_format=json",
            "-f",
            "null",
            "-",
        ]
    )
    matches = _LOUDNESS_RE.findall(stderr)
    if not matches:
        raise MediaError(f"Could not read loudness from {path}")
    payload = json.loads(matches[-1])
    return Loudness(
        integrated_lufs=_finite(float(payload["input_i"])),
        true_peak_dbtp=_finite(float(payload["input_tp"])),
    )


def _finite(value: float) -> float:
    """Digital silence measures as -inf; report a finite floor instead of invalid JSON."""
    return value if math.isfinite(value) else -99.0


def run_quality_gates(
    path: str | pathlib.Path,
    quality: dict[str, Any] | None = None,
    *,
    expected_duration: float | None = None,
    allow_silence: bool = False,
    black_min_seconds: float = 0.1,
    silence_min_seconds: float = 0.5,
    intentional_tail_seconds: float = 0.0,
) -> QualityReport:
    """Check one file against the house gates; every violation is named."""
    gates = quality or load_quality_gates_config()
    technical = gates["technical"]
    media = pathlib.Path(path)
    if not media.is_file():
        raise MediaError(f"Cannot gate a missing file: {media}")

    probe = probe_media(media)
    loudness = measure_loudness(media)
    checks: list[QualityCheck] = []

    def check(name: str, ok: bool, expected: str, actual: str) -> None:
        checks.append(QualityCheck(name=name, ok=ok, expected=expected, actual=actual))

    width, height = technical["resolution"]
    check(
        "resolution",
        (probe.width, probe.height) == (width, height),
        f"{width}x{height}",
        f"{probe.width}x{probe.height}",
    )
    check(
        "fps",
        abs(probe.fps - technical["fps"]) < 0.01,
        f"{technical['fps']} fps",
        f"{probe.fps} fps",
    )

    duration_ok = probe.duration_seconds > 0
    duration_expected = "greater than 0 s"
    if expected_duration is not None:
        duration_expected = f"{expected_duration:.2f}s +/- 0.25s"
        duration_ok = abs(probe.duration_seconds - expected_duration) <= 0.25
    check("duration", duration_ok, duration_expected, f"{probe.duration_seconds:.3f}s")

    check(
        "audio_channels",
        probe.audio_channels == technical["channels"],
        f"{technical['channels']} channels (stereo)",
        f"{probe.audio_channels}",
    )
    check(
        "audio_sample_rate",
        probe.audio_sample_rate == technical["production_rate"],
        f"{technical['production_rate']} Hz",
        f"{probe.audio_sample_rate}",
    )

    black = detect_black_spans(media, min_duration=black_min_seconds)
    check(
        "black_frames",
        not black,
        "no unintended black frames",
        "none" if not black else ", ".join(f"{start:.2f}-{end:.2f}s" for start, end in black),
    )

    silence = detect_silence_spans(media, min_duration=silence_min_seconds)
    if intentional_tail_seconds > 0 and silence:
        # The master keeps a deliberate tail after the last word; only silence that
        # reaches into it is exempt, and anything before it is still a dead gap.
        tail_start = probe.duration_seconds - intentional_tail_seconds
        clipped: list[tuple[float, float]] = []
        for start, end in silence:
            if end <= tail_start + 0.02:
                clipped.append((start, end))
            elif start < tail_start - 0.02:
                clipped.append((start, round(tail_start, 3)))
        silence = clipped
    silence_ok = allow_silence or not silence
    check(
        "dead_silence",
        silence_ok,
        "audio present" if not allow_silence else "silence allowed by request",
        "none" if not silence else ", ".join(f"{start:.2f}-{end:.2f}s" for start, end in silence),
    )

    target = technical["loudness_target_lufs"]
    tolerance = technical["loudness_tolerance_lu"]
    if allow_silence and loudness.integrated_lufs <= -70:
        # Loudness is meaningless on a deliberately silent master; say so instead of faking a pass.
        check(
            "loudness_lufs_integrated",
            True,
            "skipped: intentional silence",
            f"{loudness.integrated_lufs} LUFS",
        )
        check(
            "true_peak_dbtp",
            True,
            "skipped: intentional silence",
            f"{loudness.true_peak_dbtp} dBTP",
        )
    else:
        check(
            "loudness_lufs_integrated",
            abs(loudness.integrated_lufs - target) <= tolerance,
            f"{target} LUFS +/- {tolerance}",
            f"{loudness.integrated_lufs} LUFS",
        )
        peak_limit = technical["true_peak_dbtp_max"]
        check(
            "true_peak_dbtp",
            loudness.true_peak_dbtp <= peak_limit,
            f"<= {peak_limit} dBTP",
            f"{loudness.true_peak_dbtp} dBTP",
        )

    failures = [
        f"{item.name}: expected {item.expected}, actual {item.actual}"
        for item in checks
        if not item.ok
    ]
    return QualityReport(
        ok=not failures, checks=checks, failures=failures, probe=probe, loudness=loudness
    )
