import pathlib
from collections.abc import Callable

import pytest

from engine.edit.render import MediaError
from engine.qa.gates import run_quality_gates


def _failures(report) -> list[str]:
    return [failure.split(":", 1)[0] for failure in report.failures]


def test_normalised_master_passes_every_gate(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    video = make_video(tmp_path / "ok.mp4", seconds=3.0)
    report = run_quality_gates(video, expected_duration=3.0)
    assert report.ok, report.failures
    assert {check.name for check in report.checks} >= {
        "resolution",
        "fps",
        "duration",
        "audio_channels",
        "audio_sample_rate",
        "black_frames",
        "dead_silence",
        "loudness_lufs_integrated",
        "true_peak_dbtp",
    }


def test_black_frames_fail_the_gate(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    video = make_video(tmp_path / "black.mp4", color="0x000000", seconds=2.0)
    report = run_quality_gates(video, expected_duration=2.0)
    assert not report.ok
    assert "black_frames" in _failures(report)
    assert any("black_frames: expected" in failure for failure in report.failures)


def test_wrong_resolution_fails_the_gate(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    video = make_video(tmp_path / "small.mp4", size="720x1280", seconds=2.0)
    report = run_quality_gates(video, expected_duration=2.0)
    assert not report.ok
    assert "resolution" in _failures(report)
    assert any("720x1280" in failure for failure in report.failures)


def test_silence_fails_unless_it_is_requested(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    video = make_video(tmp_path / "silent.mp4", seconds=2.0, silent=True)

    strict = run_quality_gates(video, expected_duration=2.0)
    assert "dead_silence" in _failures(strict)

    allowed = run_quality_gates(video, expected_duration=2.0, allow_silence=True)
    assert "dead_silence" not in _failures(allowed)
    assert allowed.ok, allowed.failures


def test_duration_mismatch_is_named(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    video = make_video(tmp_path / "short.mp4", seconds=2.0)
    report = run_quality_gates(video, expected_duration=6.0)
    assert "duration" in _failures(report)


def test_missing_file_is_refused(tmp_path: pathlib.Path) -> None:
    with pytest.raises(MediaError, match="missing file"):
        run_quality_gates(tmp_path / "absent.mp4")


def test_a_deliberate_tail_is_not_reported_as_dead_silence(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path], ffmpeg_binary: str
) -> None:
    from engine.edit.render import run_media_command

    speech = make_tone(tmp_path / "speech.wav", 2.0)
    video = tmp_path / "tail.mp4"
    run_media_command(
        [
            ffmpeg_binary,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x12405A:s=1080x1920:r=30:d=2.8",
            "-i",
            str(speech),
            "-af",
            "apad=pad_dur=0.8",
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
            "-t",
            "2.8",
            str(video),
        ]
    )

    strict = run_quality_gates(video, expected_duration=2.8)
    assert "dead_silence" in _failures(strict)

    tailed = run_quality_gates(
        video, expected_duration=2.8, intentional_tail_seconds=0.8
    )
    assert "dead_silence" not in [check.name for check in tailed.checks if not check.ok]


def test_silence_before_the_tail_is_still_a_failure(
    tmp_path: pathlib.Path, ffmpeg_binary: str
) -> None:
    from engine.edit.render import run_media_command

    video = tmp_path / "gap.mp4"
    run_media_command(
        [
            ffmpeg_binary,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x12405A:s=1080x1920:r=30:d=3.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=48000:duration=1.0",
            "-af",
            "apad=pad_dur=2.0",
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
            "-t",
            "3.0",
            str(video),
        ]
    )

    report = run_quality_gates(video, expected_duration=3.0, intentional_tail_seconds=0.5)
    assert "dead_silence" in [check.name for check in report.checks if not check.ok]
