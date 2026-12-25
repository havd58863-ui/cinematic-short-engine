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
