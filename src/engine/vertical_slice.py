"""First vertical slice: direction -> audio -> MP4 -> gates, with a resumable manifest.

The slice is deliberately synthetic: colour blocks from an EDL, burned subtitle
cues and a generated tone. It exists to prove the path end to end before any
model or provider is attached, and every stage writes its result into a
RunManifest so a re-run continues instead of repeating finished work.
"""

from __future__ import annotations

import pathlib
import socket
import subprocess
from datetime import UTC, datetime
from typing import Any

from pydantic import Field

from engine.config import load_models_config, load_quality_gates_config, load_voices_config
from engine.contracts import (
    EDL,
    AccountId,
    ElementDecision,
    ElementKind,
    Provenance,
    RunManifest,
    StageName,
    StageResult,
    StageStatus,
    Storyboard,
    StoryboardShot,
    StrictModel,
    SubtitleCue,
)
from engine.edit.render import RenderResult, render_edl, require_binary, run_media_command
from engine.qa.gates import QualityReport, run_quality_gates

MANIFEST_NAME = "run_manifest.json"
VIDEO_NAME = "final.mp4"
AUDIO_NAME = "voice.wav"
QUALITY_NAME = "quality.json"
STAGES: tuple[StageName, ...] = (
    StageName.DIRECTION,
    StageName.VOICE,
    StageName.EDIT,
    StageName.QUALITY,
    StageName.DELIVERY,
)

_SLICE_COLORS = ("#0B1F33", "#12405A", "#B4741F")
_SLICE_NAMES = ("open_cold", "mechanism_teal", "final_amber")
_SLICE_WHY = (
    "Opens on cold navy so the first line reads as unresolved pressure.",
    "Holds a deeper teal while the mechanism lands, without decoration.",
    "Ends on restrained amber so the closing line feels earned, not cheerful.",
)
_SLICE_FUNCTIONS = ("hook", "mechanism", "resolution")
_SLICE_LINES = (
    "You wait for certainty before you move.",
    "So the waiting quietly becomes the decision.",
    "Move first. The certainty follows.",
)


class SliceError(RuntimeError):
    """Raised when the slice cannot run as requested (bad resume state, missing input)."""


class SliceRequest(StrictModel):
    account: AccountId = AccountId.PSYCHOLOGY
    output_dir: pathlib.Path
    run_id: str = Field(default="slice-demo", min_length=4, max_length=120)
    duration_seconds: float = Field(default=6.0, ge=5, le=8)
    silent: bool = False
    resume: bool = True
    preset: str = Field(default="veryfast", min_length=1, max_length=20)


class StageOutcome(StrictModel):
    result: StageResult
    artifacts: list[str] = Field(default_factory=list)


def _now() -> datetime:
    return datetime.now(UTC)


def _code_version() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _provenance() -> Provenance:
    models = load_models_config()
    voices = load_voices_config()
    quality = load_quality_gates_config()
    return Provenance(
        code_version=_code_version(),
        config_versions={
            "models": models["schema_version"],
            "voices": voices["schema_version"],
            "quality_gates": quality["schema_version"],
        },
        models={"writer": models["selected"]["writer"]},
        seed=0,
        started_at=_now(),
        host=socket.gethostname(),
    )


def demo_direction(request: SliceRequest) -> tuple[EDL, Storyboard, list[SubtitleCue]]:
    """Deterministic synthetic direction: three colour blocks, three spoken beats."""
    total = round(request.duration_seconds, 3)
    first = round(total / 3, 3)
    second = round(total / 3, 3)
    durations = (first, second, round(total - first - second, 3))
    starts = (0.0, first, round(first + second, 3))

    elements = [
        ElementDecision(
            kind=ElementKind.COLOR,
            name=_SLICE_NAMES[index],
            why=_SLICE_WHY[index],
            narrative_function=_SLICE_FUNCTIONS[index],
            start_seconds=starts[index],
            duration_seconds=durations[index],
            parameters={"color": _SLICE_COLORS[index]},
        )
        for index in range(3)
    ]
    edl = EDL(account=request.account, elements=elements, total_duration_seconds=total)

    storyboard = Storyboard(
        account=request.account,
        shots=[
            StoryboardShot(
                index=index,
                name=_SLICE_NAMES[index],
                prompt=f"Solid {_SLICE_COLORS[index]} frame carrying beat {_SLICE_FUNCTIONS[index]}",
                duration_seconds=durations[index],
            )
            for index in range(3)
        ],
        continuity_notes="Synthetic slice: colour continuity only, no generated imagery yet.",
    )

    cues = [
        SubtitleCue(
            index=index,
            start_seconds=round(starts[index] + 0.2, 3),
            end_seconds=round(starts[index] + durations[index] - 0.2, 3),
            text=_SLICE_LINES[index],
        )
        for index in range(3)
    ]
    return edl, storyboard, cues


def _stage_direction(request: SliceRequest, output: pathlib.Path) -> StageOutcome:
    edl, storyboard, cues = demo_direction(request)
    (output / "edl.json").write_text(edl.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (output / "storyboard.json").write_text(
        storyboard.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output / "cues.json").write_text(
        "[\n"
        + ",\n".join(cue.model_dump_json(indent=2) for cue in cues)
        + "\n]\n",
        encoding="utf-8",
    )
    return StageOutcome(
        result=StageResult(
            stage=StageName.DIRECTION,
            status=StageStatus.COMPLETED,
            artifacts=["edl.json", "storyboard.json", "cues.json"],
            metrics={"elements": len(edl.elements), "cues": len(cues)},
        ),
        artifacts=["edl.json", "storyboard.json", "cues.json"],
    )


def _stage_voice(request: SliceRequest, output: pathlib.Path) -> StageOutcome:
    binary = require_binary("ffmpeg")
    target = output / AUDIO_NAME
    duration = f"{request.duration_seconds:.3f}"
    if request.silent:
        source = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        filters: list[str] = []
    else:
        source = [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=220:sample_rate=48000:duration={duration}",
        ]
        filters = ["-af", "volume=-18dB"]
    run_media_command(
        [
            binary,
            "-hide_banner",
            "-nostdin",
            "-y",
            *source,
            *filters,
            "-t",
            duration,
            "-ac",
            "2",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(target.resolve()),
        ]
    )
    return StageOutcome(
        result=StageResult(
            stage=StageName.VOICE,
            status=StageStatus.COMPLETED,
            artifacts=[AUDIO_NAME],
            metrics={"silent": request.silent, "duration_seconds": request.duration_seconds},
        ),
        artifacts=[AUDIO_NAME],
    )


def _stage_edit(request: SliceRequest, output: pathlib.Path) -> StageOutcome:
    edl, _, cues = demo_direction(request)
    render: RenderResult = render_edl(
        edl,
        cues,
        output / AUDIO_NAME,
        output / VIDEO_NAME,
        preset=request.preset,
    )
    return StageOutcome(
        result=StageResult(
            stage=StageName.EDIT,
            status=StageStatus.COMPLETED,
            artifacts=[VIDEO_NAME, pathlib.Path(render.subtitle_path).name],
            metrics={
                "duration_seconds": render.duration_seconds,
                "elements": render.elements,
                "cues": render.cues,
            },
        ),
        artifacts=[VIDEO_NAME, pathlib.Path(render.subtitle_path).name],
    )


def _stage_quality(request: SliceRequest, output: pathlib.Path) -> StageOutcome:
    report: QualityReport = run_quality_gates(
        output / VIDEO_NAME,
        expected_duration=request.duration_seconds,
        allow_silence=request.silent,
    )
    (output / QUALITY_NAME).write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    metrics: dict[str, float | int | str | bool] = {"checks": len(report.checks)}
    if report.loudness is not None:
        metrics["loudness_lufs"] = report.loudness.integrated_lufs
        metrics["true_peak_dbtp"] = report.loudness.true_peak_dbtp
    if report.ok:
        return StageOutcome(
            result=StageResult(
                stage=StageName.QUALITY,
                status=StageStatus.COMPLETED,
                artifacts=[QUALITY_NAME],
                metrics=metrics,
            ),
            artifacts=[QUALITY_NAME],
        )
    return StageOutcome(
        result=StageResult(
            stage=StageName.QUALITY,
            status=StageStatus.FAILED,
            artifacts=[QUALITY_NAME],
            metrics=metrics,
            error="; ".join(report.failures),
        ),
        artifacts=[QUALITY_NAME],
    )


def _stage_delivery(request: SliceRequest, output: pathlib.Path) -> StageOutcome:
    missing = [name for name in (VIDEO_NAME, QUALITY_NAME) if not (output / name).is_file()]
    if missing:
        raise SliceError(f"Delivery is missing required artifacts: {', '.join(missing)}")
    return StageOutcome(
        result=StageResult(
            stage=StageName.DELIVERY,
            status=StageStatus.COMPLETED,
            artifacts=[MANIFEST_NAME],
            metrics={"video": VIDEO_NAME},
        ),
        artifacts=[MANIFEST_NAME],
    )


_RUNNERS = {
    StageName.DIRECTION: _stage_direction,
    StageName.VOICE: _stage_voice,
    StageName.EDIT: _stage_edit,
    StageName.QUALITY: _stage_quality,
    StageName.DELIVERY: _stage_delivery,
}


def _write_manifest(path: pathlib.Path, manifest: RunManifest) -> None:
    validated = RunManifest.model_validate(manifest.model_dump())
    path.write_text(validated.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _load_manifest(path: pathlib.Path) -> RunManifest | None:
    if not path.is_file():
        return None
    return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))


def _check_request_matches_manifest(manifest: RunManifest, request: SliceRequest) -> None:
    voice = manifest.stages.get(StageName.VOICE)
    if voice is None or voice.status is not StageStatus.COMPLETED:
        return
    recorded_silent = bool(voice.metrics.get("silent"))
    if recorded_silent != request.silent:
        raise SliceError(
            f"{MANIFEST_NAME} was built with silent={recorded_silent}; use --no-resume or a new "
            "--run-id to change the audio mode"
        )
    recorded_duration = voice.metrics.get("duration_seconds")
    if isinstance(recorded_duration, int | float) and (
        abs(float(recorded_duration) - request.duration_seconds) > 0.001
    ):
        raise SliceError(
            f"{MANIFEST_NAME} was built for {recorded_duration}s, not "
            f"{request.duration_seconds}s; use --no-resume or a new --run-id"
        )


def _stage_is_done(manifest: RunManifest, stage: StageName, output: pathlib.Path) -> bool:
    result = manifest.stages.get(stage)
    if result is None or result.status is not StageStatus.COMPLETED:
        return False
    return all((output / artifact).is_file() for artifact in result.artifacts)


def run_slice(request: SliceRequest) -> dict[str, Any]:
    output = request.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / MANIFEST_NAME

    manifest = _load_manifest(manifest_path) if request.resume else None
    resumed = manifest is not None
    if manifest is not None:
        if manifest.account is not request.account:
            raise SliceError(
                f"{manifest_path} belongs to {manifest.account.value}, not {request.account.value}"
            )
        if manifest.run_id != request.run_id:
            raise SliceError(
                f"{manifest_path} belongs to run {manifest.run_id!r}, not {request.run_id!r}"
            )
        _check_request_matches_manifest(manifest, request)
    else:
        manifest = RunManifest(
            run_id=request.run_id,
            account=request.account,
            created_at=_now(),
            provenance=_provenance(),
            resumable=True,
            resume_from=STAGES[0],
        )
        _write_manifest(manifest_path, manifest)

    skipped: list[str] = []
    for index, stage in enumerate(STAGES):
        if _stage_is_done(manifest, stage, output):
            skipped.append(stage.value)
            continue
        outcome = _RUNNERS[stage](request, output)
        for later in STAGES[index + 1:]:
            manifest.stages.pop(later, None)
        manifest.stages[stage] = outcome.result
        next_stage = STAGES[index + 1] if index + 1 < len(STAGES) else None
        manifest.resumable = next_stage is not None
        manifest.resume_from = next_stage
        _write_manifest(manifest_path, manifest)
        if outcome.result.status is StageStatus.FAILED:
            return {
                "ok": False,
                "run_id": manifest.run_id,
                "output_dir": str(output),
                "failed_stage": stage.value,
                "error": outcome.result.error,
                "skipped_stages": skipped,
                "manifest": str(manifest_path),
            }

    return {
        "ok": True,
        "run_id": manifest.run_id,
        "output_dir": str(output),
        "video": str(output / VIDEO_NAME),
        "duration_seconds": request.duration_seconds,
        "resumed": resumed,
        "skipped_stages": skipped,
        "stages": {stage.value: manifest.stages[stage].status.value for stage in STAGES},
        "manifest": str(manifest_path),
    }
