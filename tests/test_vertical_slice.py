import json
import pathlib
from collections.abc import Callable

import pytest

from engine.cli import main
from engine.contracts import StageStatus
from engine.vertical_slice import (
    MANIFEST_NAME,
    STAGES,
    SliceError,
    SliceRequest,
    _stage_quality,
    run_slice,
)


def _request(tmp_path: pathlib.Path, **overrides) -> SliceRequest:
    values = {
        "output_dir": tmp_path / "run",
        "run_id": "slice-test",
        "duration_seconds": 5.0,
        "preset": "ultrafast",
    }
    values.update(overrides)
    return SliceRequest(**values)


def _manifest(run_dir: pathlib.Path) -> dict:
    return json.loads((run_dir / MANIFEST_NAME).read_text(encoding="utf-8"))


def test_cli_renders_and_gates_an_mp4(tmp_path: pathlib.Path) -> None:
    exit_code = main(
        [
            "run-vertical-slice",
            "--output-dir",
            str(tmp_path / "run"),
            "--run-id",
            "slice-test",
            "--duration",
            "5",
            "--preset",
            "ultrafast",
            "--json",
        ]
    )
    assert exit_code == 0
    run_dir = tmp_path / "run"
    assert (run_dir / "final.mp4").stat().st_size > 0
    assert (run_dir / "final.ass").is_file()
    assert (run_dir / "quality.json").is_file()

    manifest = _manifest(run_dir)
    assert manifest["resumable"] is False
    assert manifest["resume_from"] is None
    assert set(manifest["stages"]) == {stage.value for stage in STAGES}
    assert all(result["status"] == "completed" for result in manifest["stages"].values())


def test_resume_skips_every_completed_stage(tmp_path: pathlib.Path) -> None:
    run_slice(_request(tmp_path))
    second = run_slice(_request(tmp_path))
    assert second["ok"] is True
    assert second["resumed"] is True
    assert second["skipped_stages"] == [stage.value for stage in STAGES]


def test_deleting_an_artifact_reruns_that_stage_and_the_ones_after(tmp_path: pathlib.Path) -> None:
    run_slice(_request(tmp_path))
    (tmp_path / "run" / "final.mp4").unlink()

    second = run_slice(_request(tmp_path))

    assert second["ok"] is True
    assert "08_edit" not in second["skipped_stages"]
    assert "09_quality" not in second["skipped_stages"]
    assert (tmp_path / "run" / "final.mp4").is_file()


def test_changing_the_duration_on_resume_is_refused(tmp_path: pathlib.Path) -> None:
    run_slice(_request(tmp_path))
    with pytest.raises(SliceError, match="was built for 5.0s"):
        run_slice(_request(tmp_path, duration_seconds=6.0))


def test_silent_run_passes_when_silence_is_requested(tmp_path: pathlib.Path) -> None:
    result = run_slice(_request(tmp_path, silent=True))
    assert result["ok"] is True
    report = json.loads((tmp_path / "run" / "quality.json").read_text(encoding="utf-8"))
    silence_check = next(c for c in report["checks"] if c["name"] == "dead_silence")
    assert silence_check["ok"] is True
    assert silence_check["expected"] == "silence allowed by request"


def test_quality_stage_fails_a_black_master(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    make_video(run_dir / "final.mp4", color="0x000000", seconds=2.0)

    outcome = _stage_quality(_request(tmp_path), run_dir)

    assert outcome.result.status is StageStatus.FAILED
    assert "black_frames" in (outcome.result.error or "")
    assert (run_dir / "quality.json").is_file()


def test_cli_exits_1_when_the_gate_fails(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    request = _request(tmp_path)
    run_dir = tmp_path / "run"
    assert run_slice(request)["ok"] is True

    make_video(run_dir / "final.mp4", color="0x000000", seconds=5.0)
    manifest = _manifest(run_dir)
    manifest["stages"].pop("09_quality")
    manifest["stages"].pop("11_delivery")
    manifest["resumable"] = True
    manifest["resume_from"] = "09_quality"
    (run_dir / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    exit_code = main(
        [
            "run-vertical-slice",
            "--output-dir",
            str(run_dir),
            "--run-id",
            "slice-test",
            "--duration",
            "5",
            "--preset",
            "ultrafast",
            "--json",
        ]
    )

    assert exit_code == 1
    assert _manifest(run_dir)["stages"]["09_quality"]["status"] == "failed"
