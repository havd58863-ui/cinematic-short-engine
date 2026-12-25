"""End-to-end local pipeline: every stage, a rejection with a reason, and a resume."""

import json
import pathlib

import pytest

from engine.approvals import APPROVALS_NAME, load_approvals
from engine.cli import main
from engine.contracts import AccountId, ApprovalDecision
from engine.edit.render import run_media_command
from engine.orchestrator import STAGES, PipelineError, PipelineRequest, run_pipeline
from engine.qa.gates import probe_media
from engine.visuals.checks import check_shot
from engine.visuals.shots import ShotResult, StubShotProvider

ARTIFACTS = (
    "script.json",
    "storyboard.json",
    "edl.json",
    "voice.wav",
    "voice_mastered.wav",
    "final.mp4",
    "quality.json",
    APPROVALS_NAME,
    "delivery.json",
)


def _request(tmp_path: pathlib.Path, **overrides) -> PipelineRequest:
    values = {
        "account": AccountId.PSYCHOLOGY,
        "output_dir": tmp_path / "run",
        "run_id": "pipe-test",
        "duration_seconds": 5.0,
        "preset": "ultrafast",
    }
    values.update(overrides)
    return PipelineRequest(**values)


def _manifest(run_dir: pathlib.Path) -> dict:
    return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))


def test_offline_pipeline_completes_every_stage(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path))

    assert result["ok"] is True, result.get("error")
    assert result["offline"] is True
    assert result["skipped_stages"] == []
    assert set(result["stages"]) == {stage.value for stage in STAGES}
    assert set(result["stages"].values()) == {"completed"}

    run_dir = tmp_path / "run"
    for name in ARTIFACTS:
        assert (run_dir / name).is_file(), name
    shots = json.loads((run_dir / "shots.json").read_text(encoding="utf-8"))
    assert len(shots) == 3
    assert all(shot["check"]["ok"] for shot in shots)
    assert {shot["provider"] for shot in shots} == {"stub"}

    quality = json.loads((run_dir / "quality.json").read_text(encoding="utf-8"))
    assert quality["ok"] is True
    assert quality["probe"]["width"] == 1080
    assert quality["probe"]["height"] == 1920

    manifest = _manifest(run_dir)
    assert manifest["resumable"] is False
    assert manifest["resume_from"] is None

    delivery = json.loads((run_dir / "delivery.json").read_text(encoding="utf-8"))
    assert delivery["video"] == "final.mp4"
    assert delivery["approved_by"] == "local-stub"
    assert [event.decision for event in load_approvals(run_dir)] == [ApprovalDecision.APPROVED]


def test_rejection_stops_before_delivery_and_keeps_the_reason(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path, approval="rejected"))

    assert result["ok"] is False
    assert result["failed_stage"] == "10_approval"
    assert "approval rejected" in result["error"]

    run_dir = tmp_path / "run"
    events = load_approvals(run_dir)
    assert [event.decision for event in events] == [ApprovalDecision.REJECTED]
    assert len(events[0].note.split()) >= 3
    assert not (run_dir / "delivery.json").exists()
    assert _manifest(run_dir)["stages"]["10_approval"]["status"] == "failed"


def test_approval_can_supersede_a_rejection(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path, approval="rejected"))["ok"] is False

    result = run_pipeline(_request(tmp_path, approval="approved"))

    assert result["ok"] is True
    assert "10_approval" not in result["skipped_stages"]
    decisions = [event.decision for event in load_approvals(tmp_path / "run")]
    assert decisions == [ApprovalDecision.REJECTED, ApprovalDecision.APPROVED]


def test_resume_skips_finished_stages_and_replays_the_approval(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path))["ok"] is True

    second = run_pipeline(_request(tmp_path))

    assert second["ok"] is True
    assert second["resumed"] is True
    assert second["skipped_stages"] == [stage.value for stage in STAGES]
    assert len(load_approvals(tmp_path / "run")) == 1


def test_a_missing_master_reruns_the_cut_and_every_later_stage(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path))["ok"] is True
    (tmp_path / "run" / "final.mp4").unlink()

    second = run_pipeline(_request(tmp_path))

    assert second["ok"] is True
    for stage in ("08_edit", "09_quality", "10_approval", "11_delivery"):
        assert stage not in second["skipped_stages"]
    assert (tmp_path / "run" / "final.mp4").is_file()
    assert len(load_approvals(tmp_path / "run")) == 1


def test_a_changed_request_is_refused_on_resume(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path))["ok"] is True

    with pytest.raises(PipelineError, match="duration_seconds"):
        run_pipeline(_request(tmp_path, duration_seconds=6.0))


def test_a_black_shot_stops_the_generation_stage(tmp_path: pathlib.Path) -> None:
    class BlackShots:
        name = "black"

        def generate(self, request) -> ShotResult:
            request.output_path.parent.mkdir(parents=True, exist_ok=True)
            run_media_command(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c=0x000000:s=1080x1920:r=30:d={request.duration_seconds:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    str(request.output_path),
                ]
            )
            return ShotResult(
                shot_id=request.shot_id,
                path=str(request.output_path),
                provider=self.name,
                duration_seconds=request.duration_seconds,
                check=check_shot(request.output_path),
            )

    result = run_pipeline(_request(tmp_path), shots=BlackShots())

    assert result["ok"] is False
    assert result["failed_stage"] == "07_generation"
    assert "frame is black" in result["error"]
    assert not (tmp_path / "run" / "final.mp4").exists()


def test_offline_run_needs_no_keys(tmp_path: pathlib.Path, monkeypatch) -> None:
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "REACTOR_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "OLLAMA_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)

    result = run_pipeline(_request(tmp_path))

    assert result["ok"] is True, result.get("error")


def test_cli_runs_the_local_pipeline(tmp_path: pathlib.Path, capsys) -> None:
    exit_code = main(
        [
            "run-pipeline",
            "--output-dir",
            str(tmp_path / "cli-run"),
            "--run-id",
            "cli-local",
            "--duration",
            "5",
            "--preset",
            "ultrafast",
            "--json",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert (tmp_path / "cli-run" / "final.mp4").is_file()


def test_cli_exits_1_on_a_rejection(tmp_path: pathlib.Path, capsys) -> None:
    exit_code = main(
        [
            "run-pipeline",
            "--output-dir",
            str(tmp_path / "cli-run"),
            "--run-id",
            "cli-local",
            "--duration",
            "5",
            "--preset",
            "ultrafast",
            "--approval",
            "rejected",
            "--json",
        ]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["failed_stage"] == "10_approval"


def test_references_are_drawn_before_the_shots(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path))

    assert result["ok"] is True, result.get("error")
    run_dir = tmp_path / "run"
    references = json.loads((run_dir / "references.json").read_text(encoding="utf-8"))
    assert [entry["role"] for entry in references] == ["character", "scene", "scene", "scene"]
    assert all(entry["provider"] == "stub" for entry in references)
    assert (run_dir / "references" / "character.png").is_file()

    shots = json.loads((run_dir / "shots.json").read_text(encoding="utf-8"))
    assert all(len(shot["references"]) == 2 for shot in shots)
    assert shots[0]["references"][0].endswith("character.png")
    assert shots[0]["references"][1].endswith("shot_01_hook_scene.png")

    metrics = _manifest(run_dir)["stages"]["07_generation"]["metrics"]
    assert metrics["references"] == 4
    assert "references.json" in _manifest(run_dir)["stages"]["07_generation"]["artifacts"]


def test_references_can_be_switched_off(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path, references=False))

    assert result["ok"] is True, result.get("error")
    run_dir = tmp_path / "run"
    assert not (run_dir / "references.json").exists()
    shots = json.loads((run_dir / "shots.json").read_text(encoding="utf-8"))
    assert all(shot["references"] == [] for shot in shots)
    assert _manifest(run_dir)["stages"]["07_generation"]["metrics"]["references"] == 0


def test_a_small_shot_is_lifted_to_the_master(tmp_path: pathlib.Path) -> None:
    shots = StubShotProvider(preset="ultrafast", size="540x960")

    result = run_pipeline(_request(tmp_path, upscaler="ffmpeg"), shots=shots)

    assert result["ok"] is True, result.get("error")
    run_dir = tmp_path / "run"
    recorded = json.loads((run_dir / "shots.json").read_text(encoding="utf-8"))
    assert {shot["upscale"]["method"] for shot in recorded} == {"ffmpeg"}
    assert all(shot["upscale"]["upscaled"] for shot in recorded)
    assert all(shot["check"]["ok"] for shot in recorded)
    probe = probe_media(run_dir / "final.mp4")
    assert (probe.width, probe.height) == (1080, 1920)
    assert _manifest(run_dir)["stages"]["07_generation"]["metrics"]["upscaled"] == 3


def test_a_small_shot_fails_when_upscaling_is_off(tmp_path: pathlib.Path) -> None:
    shots = StubShotProvider(preset="ultrafast", size="540x960")

    result = run_pipeline(_request(tmp_path, upscaler="none"), shots=shots)

    assert result["ok"] is False
    assert result["failed_stage"] == "07_generation"
    assert "1080x1920" in result["error"]


def test_changing_the_upscaler_on_resume_is_refused(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path, upscaler="ffmpeg"))["ok"] is True

    with pytest.raises(PipelineError, match="upscaler"):
        run_pipeline(_request(tmp_path, upscaler="none"))
