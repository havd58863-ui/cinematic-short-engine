"""End-to-end local pipeline: every stage, a rejection with a reason, and a resume."""

import fcntl
import json
import pathlib
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from engine.approvals import APPROVALS_NAME, load_approvals, record_approval
from engine.cli import main
from engine.contracts import AccountId, ApprovalDecision, ApprovalEvent, StageName
from engine.edit.render import run_media_command
from engine.events import read_events, read_status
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


class _DirectoryWatcher:
    """Refuses a shot whose output directory the stage did not create first."""

    def __init__(self) -> None:
        self._inner = StubShotProvider()
        self.name = self._inner.name
        self.parents_existed: list[bool] = []

    def generate(self, request):
        self.parents_existed.append(request.output_path.parent.is_dir())
        return self._inner.generate(request)


def test_the_generation_stage_creates_the_shot_directory_first(
    tmp_path: pathlib.Path,
) -> None:
    watcher = _DirectoryWatcher()

    result = run_pipeline(_request(tmp_path), shots=watcher)

    assert result["ok"] is True, result.get("error")
    assert watcher.parents_existed
    assert all(watcher.parents_existed)
    assert (tmp_path / "run" / "shots").is_dir()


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


def test_a_live_run_names_every_missing_key_before_spending(tmp_path: pathlib.Path, monkeypatch) -> None:
    for name in (
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "GEMINI_API_KEY",
        "REACTOR_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(PipelineError, match="missing GEMINI_API_KEY") as caught:
        run_pipeline(_request(tmp_path, offline=False))

    message = str(caught.value)
    for name in ("CLOUDFLARE_API_TOKEN", "REACTOR_API_KEY", "TELEGRAM_CHAT_ID"):
        assert name in message
    assert not (tmp_path / "run" / "run_manifest.json").exists()


def test_an_offline_run_skips_the_live_preflight(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert run_pipeline(_request(tmp_path))["ok"] is True


def test_every_stage_is_appended_to_the_event_log(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path))
    assert result["ok"] is True, result.get("error")

    events = read_events(tmp_path / "run")

    assert [event["stage"] for event in events] == [stage.value for stage in STAGES]
    assert {event["status"] for event in events} == {"completed"}
    assert all(event["duration_seconds"] is not None for event in events)
    assert all(event["run_id"] == "pipe-test" for event in events)


def test_the_status_snapshot_reports_the_finished_run(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path))["ok"] is True

    status = read_status(tmp_path / "run")

    assert status is not None
    assert status["state"] == "completed"
    assert status["run_id"] == "pipe-test"
    assert status["account"] == AccountId.PSYCHOLOGY.value
    assert set(status["stages"]) == {stage.value for stage in STAGES}
    assert status["elapsed_seconds"] > 0


def test_a_rejection_leaves_the_status_snapshot_on_failed(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path, approval="rejected"))["ok"] is False

    status = read_status(tmp_path / "run")

    assert status is not None
    assert status["state"] == "failed"
    assert status["current_stage"] == "10_approval"


def test_the_manifest_is_written_atomically(tmp_path: pathlib.Path) -> None:
    run_pipeline(_request(tmp_path))

    leftovers = [path.name for path in (tmp_path / "run").iterdir() if path.name.endswith(".tmp")]

    assert leftovers == []


def test_a_second_run_on_the_same_directory_is_refused(tmp_path: pathlib.Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    handle = (run_dir / ".run.lock").open("a+", encoding="utf-8")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(PipelineError, match="already being written"):
            run_pipeline(_request(tmp_path))
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()

    assert run_pipeline(_request(tmp_path))["ok"] is True


def test_delivery_refuses_an_approval_stamped_for_the_other_account(tmp_path: pathlib.Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record_approval(
        run_dir,
        ApprovalEvent(
            run_id="pipe-test",
            stage=StageName.APPROVAL,
            approver="owner",
            decision=ApprovalDecision.APPROVED,
            decided_at=datetime.now(UTC),
            artifact_refs=["final.mp4"],
            account=AccountId.STORYTELLING,
        ),
    )

    result = run_pipeline(_request(tmp_path))

    assert result["ok"] is False
    assert result["failed_stage"] == "11_delivery"
    assert "account" in result["error"]


def test_the_edit_stage_refuses_a_foreign_edl(tmp_path: pathlib.Path) -> None:
    assert run_pipeline(_request(tmp_path, duration_seconds=5.0))["ok"] is True
    run_dir = tmp_path / "run"
    document = json.loads((run_dir / "edl.json").read_text(encoding="utf-8"))
    document["account"] = AccountId.STORYTELLING.value
    (run_dir / "edl.json").write_text(json.dumps(document), encoding="utf-8")
    (run_dir / "final.mp4").unlink()

    result = run_pipeline(_request(tmp_path))

    assert result["ok"] is False
    assert result["failed_stage"] == "08_edit"
    assert "editing across accounts" in result["error"]


def test_the_script_mode_picks_the_writer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engine.brain.gemini import GeminiClient
    from engine.brain.ollama import OllamaClient
    from engine.brain.stub import PreparedScriptClient, StubScriptClient
    from engine.orchestrator import build_script_client

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    prepared = tmp_path / "script.json"
    prepared.write_text("{}", encoding="utf-8")

    assert isinstance(build_script_client(_request(tmp_path)), StubScriptClient)
    assert isinstance(build_script_client(_request(tmp_path, script_mode="gemini")), GeminiClient)
    assert isinstance(
        build_script_client(_request(tmp_path, script_mode="ollama", offline=False)), OllamaClient
    )
    assert isinstance(
        build_script_client(_request(tmp_path, script_mode="stub", offline=False)), StubScriptClient
    )
    assert isinstance(
        build_script_client(
            _request(tmp_path, script_mode="file", offline=False, script_file=str(prepared))
        ),
        PreparedScriptClient,
    )


def test_a_live_auto_run_prefers_the_gemini_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from engine.brain.gemini import GeminiClient
    from engine.brain.ollama import OllamaClient
    from engine.orchestrator import build_script_client

    live_auto = _request(tmp_path, script_mode="auto", offline=False)

    monkeypatch.setenv("GEMINI_API_KEY", "env-only-key")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    assert isinstance(build_script_client(live_auto), GeminiClient)

    monkeypatch.delenv("GEMINI_API_KEY")
    assert isinstance(build_script_client(live_auto), OllamaClient)

    monkeypatch.delenv("OLLAMA_BASE_URL")
    # No key and no local server: Gemini names the missing key instead of a dead port.
    assert isinstance(build_script_client(live_auto), GeminiClient)


def test_a_script_file_needs_the_file_mode(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValidationError, match="needs script_file"):
        _request(tmp_path, script_mode="file")
    with pytest.raises(ValidationError, match="only read when script_mode is 'file'"):
        _request(tmp_path, script_mode="stub", script_file="script.json")


def test_a_stub_script_still_runs_every_stage(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path, script_mode="stub", offline=True))

    assert result["ok"] is True, result.get("error")
    script_stage = _manifest(tmp_path / "run")["stages"]["04_script"]
    assert script_stage["metrics"]["script_mode"] == "stub"
    assert script_stage["metrics"]["writer"] == "stub"


def test_a_prepared_script_drives_the_offline_pipeline(tmp_path: pathlib.Path) -> None:
    from engine.brain.stub import StubScriptClient

    prepared = tmp_path / "script.json"
    prepared.write_text(
        json.dumps(StubScriptClient(account=AccountId.STORYTELLING).script()), encoding="utf-8"
    )

    result = run_pipeline(
        _request(
            tmp_path,
            account=AccountId.STORYTELLING,
            script_mode="file",
            script_file=str(prepared),
        )
    )

    assert result["ok"] is True, result.get("error")
    script_stage = _manifest(tmp_path / "run")["stages"]["04_script"]
    assert script_stage["metrics"]["writer"] == "prepared"


def test_a_missing_ollama_server_hints_at_the_stub_mode(tmp_path: pathlib.Path) -> None:
    from engine.brain.ollama import OllamaError
    from engine.orchestrator.pipeline import PipelineContext, _stage_script

    class Unreachable:
        model = "ollama"

        def generate_json(self, prompt: str, *, seed: int = 0):
            raise OllamaError("connection refused")

    request = _request(tmp_path, script_mode="auto", offline=False)
    (tmp_path / "run").mkdir(parents=True, exist_ok=True)
    context = PipelineContext(
        request=request,
        script_client=Unreachable(),
        voice=None,
        shots=None,
        approvals=None,
        references_provider=None,
    )

    outcome = _stage_script(context)

    assert outcome.result.status.value == "failed"
    assert "--script-mode stub" in outcome.result.error
    assert "connection refused" in outcome.result.error


def test_an_offline_run_records_the_skipped_music_and_cues(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path))

    assert result["ok"] is True, result.get("error")
    run_dir = tmp_path / "run"
    music = json.loads((run_dir / "music.json").read_text(encoding="utf-8"))
    sfx = json.loads((run_dir / "sfx.json").read_text(encoding="utf-8"))
    assert music["status"] == "skipped"
    assert "offline" in music["reason"]
    assert sfx["cues"] == []
    assert sfx["skipped"] and all("offline" in reason for reason in sfx["skipped"])

    metrics = _manifest(run_dir)["stages"]["08_edit"]["metrics"]
    assert metrics["music"] == "skipped"
    assert "offline" in metrics["music_reason"]
    assert metrics["sfx"] == 0
    assert metrics["transitions"] == 2
    assert metrics["duration_seconds"] >= metrics["audio_seconds"]


def test_every_beat_keeps_its_own_shot_and_prompt(tmp_path: pathlib.Path) -> None:
    result = run_pipeline(_request(tmp_path))

    assert result["ok"] is True, result.get("error")
    run_dir = tmp_path / "run"
    script = json.loads((run_dir / "script.json").read_text(encoding="utf-8"))
    storyboard = json.loads((run_dir / "storyboard.json").read_text(encoding="utf-8"))
    from engine.validation import load_script_constraints

    fields = load_script_constraints(AccountId.PSYCHOLOGY).spoken_fields
    beats = [shot["name"].split("_", 2)[2] for shot in storyboard["shots"]]
    # A five second test clip uses the three-beat shape, and each beat gets its own shot.
    assert len(beats) == len(set(beats)) == 3
    assert set(beats) == {"hook", "psychological_mechanism", "final_line"}
    assert set(beats) <= set(fields)
    for shot in storyboard["shots"]:
        beat = shot["name"].split("_", 2)[2].replace("_", " ")
        assert f"The {beat} beat says:" in shot["prompt"]
        assert "Poetic Stillness" in shot["prompt"]
    assert script["hook"][:12] in storyboard["shots"][0]["prompt"]

    line_metrics = _manifest(run_dir)["stages"]["07_generation"]["metrics"]
    assert json.loads(line_metrics["models"]) == {"stub": 3}
    assert line_metrics["model_fallbacks"] == 0


def test_a_beat_without_its_own_shot_is_named(tmp_path: pathlib.Path) -> None:
    from types import SimpleNamespace

    from engine.orchestrator.timing import beats_without_shots

    script = {"hook": "one two", "curiosity": "three four", "final_line": "five"}
    plan = [
        SimpleNamespace(beat="hook"),
        SimpleNamespace(beat="hook"),
        SimpleNamespace(beat="final_line"),
    ]

    assert beats_without_shots(script, ["hook", "curiosity", "final_line"], plan) == ["curiosity"]
