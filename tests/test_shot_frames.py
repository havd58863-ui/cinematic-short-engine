"""Frame encoding: real frame shapes, odd sizes, and an ffmpeg that refuses the work."""

from __future__ import annotations

import json
import pathlib
import subprocess

import numpy as np
import pytest

from engine.contracts import AccountId
from engine.orchestrator import PipelineRequest, run_pipeline
from engine.qa.gates import probe_media
from engine.visuals.shots import ShotError, ShotRequest, ShotResult, _encode_frames

COLOUR = (30, 120, 200)


def _frames(count: int, *, height: int, width: int, channels: int = 3) -> list[np.ndarray]:
    pixel = (*COLOUR, 255)[:channels]
    return [
        np.full((height, width, channels), pixel, dtype=np.uint8) for _ in range(count)
    ]


def _first_pixel(path: pathlib.Path, ffmpeg_binary: str) -> tuple[int, int, int]:
    raw = subprocess.run(
        [
            ffmpeg_binary,
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return raw[0], raw[1], raw[2]


def test_odd_dimensions_are_padded_instead_of_refused(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    output = tmp_path / "odd.mp4"

    _encode_frames(_frames(4, height=121, width=65), output, fps=30)

    probe = probe_media(output)
    assert (probe.width, probe.height) == (66, 122)


def test_a_four_channel_frame_keeps_its_colour_order(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    output = tmp_path / "rgba.mp4"

    _encode_frames(_frames(4, height=30, width=42, channels=4), output, fps=30)

    probe = probe_media(output)
    assert (probe.width, probe.height) == (42, 30)
    assert _first_pixel(output, ffmpeg_binary) == pytest.approx(COLOUR, abs=25)


def test_a_transparent_frame_keeps_its_colour(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    frame = np.zeros((16, 16, 4), dtype=np.uint8)
    frame[..., :3] = (200, 40, 10)

    output = tmp_path / "transparent.mp4"
    _encode_frames([frame] * 3, output, fps=30)

    assert _first_pixel(output, ffmpeg_binary) == pytest.approx((200, 40, 10), abs=25)


def _fake_ffmpeg(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    fake = binary_dir / "ffmpeg"
    fake.write_text(f"#!/bin/sh\n{script}", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary_dir}:/usr/bin:/bin")


def test_ffmpeg_stderr_reaches_the_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_ffmpeg(
        tmp_path,
        monkeypatch,
        "echo \"Unknown encoder 'libx264'\" >&2\necho 'Conversion failed!' >&2\nexit 3\n",
    )

    with pytest.raises(ShotError) as caught:
        _encode_frames(_frames(4, height=32, width=48), tmp_path / "shot.mp4", fps=30)

    message = str(caught.value)
    assert "exit 3" in message
    assert "Unknown encoder 'libx264'" in message
    assert "Conversion failed!" in message
    assert "48x32x3" in message


def test_a_closed_pipe_is_not_reported_as_a_bare_broken_pipe(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "exit 0\n")
    # Big enough frames that the first write meets a closed pipe, not a pipe buffer.
    big = _frames(8, height=400, width=400)

    with pytest.raises(ShotError, match="the pipe closed early"):
        _encode_frames(big, tmp_path / "shot.mp4", fps=30)


def test_a_frame_that_changes_shape_mid_shot_is_named(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    frames = [*_frames(2, height=32, width=48), *_frames(2, height=32, width=50)]

    with pytest.raises(ShotError, match="changed the frame shape mid-shot: 48x32x3 then 50x32x3"):
        _encode_frames(frames, tmp_path / "shot.mp4", fps=30)


def test_a_non_uint8_frame_is_refused_before_ffmpeg_starts(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    with pytest.raises(ShotError, match="dtype float32"):
        _encode_frames([np.zeros((16, 16, 3), dtype=np.float32)], tmp_path / "shot.mp4", fps=30)


def test_an_unsupported_channel_count_is_refused(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    with pytest.raises(ShotError, match="1 channels"):
        _encode_frames([np.zeros((16, 16, 1), dtype=np.uint8)], tmp_path / "shot.mp4", fps=30)


def test_no_frames_is_an_error_not_an_index_error(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ShotError, match="at least one frame"):
        _encode_frames([], tmp_path / "shot.mp4", fps=30)


def test_a_missing_output_directory_is_created_before_ffmpeg(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    output = tmp_path / "runs" / "live-8" / "shots" / "shot_01_hook.mp4"
    assert not output.parent.exists()

    _encode_frames(_frames(4, height=32, width=48), output, fps=30)

    assert output.is_file()
    probe = probe_media(output)
    assert (probe.width, probe.height) == (48, 32)


class _BrokenShotProvider:
    """A capture that fails the way the first live run did."""

    name = "broken"

    def generate(self, request: ShotRequest) -> ShotResult:
        raise BrokenPipeError(32, "Broken pipe")


def test_an_escaping_stage_error_is_recorded_not_raised(tmp_path: pathlib.Path) -> None:
    request = PipelineRequest(
        account=AccountId.PSYCHOLOGY,
        output_dir=tmp_path / "run",
        run_id="broken-pipe",
        duration_seconds=5.0,
        preset="ultrafast",
    )

    result = run_pipeline(request, shots=_BrokenShotProvider())

    assert result["ok"] is False
    assert result["failed_stage"] == "07_generation"
    assert "BrokenPipeError" in result["error"]
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["07_generation"]["status"] == "failed"
    assert "BrokenPipeError" in manifest["stages"]["07_generation"]["error"]
