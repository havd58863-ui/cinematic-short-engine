"""The full pipeline: write -> direct -> speak -> shoot -> cut -> gate -> approve -> deliver.

Every stage writes into a resumable `RunManifest`, and each provider sits behind
an interface with a local stub, so `--offline` runs the whole chain with no
internet, no keys and no paid call. Before shooting, the generation stage draws
the character and scene references from the storyboard and hands them to every
shot; after each shot it lifts the file to 1080x1920 when it came back smaller.
A human approval gate sits between the quality gates and delivery; a rejection
stops the run with its written reason.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import Field, model_validator

from engine.alerts import notify_stage_failure
from engine.approvals import (
    APPROVALS_NAME,
    ApprovalChannel,
    ApprovalError,
    ApprovalRequest,
    StubApprovalChannel,
    TelegramApprovalChannel,
    latest_approval,
    load_approvals,
    record_approval,
)
from engine.audio.mastering import TAIL_PAD_SECONDS, master_audio
from engine.audio.music import MUSIC_RECORD, select_music
from engine.audio.providers import SynthesisResult, VoiceError, VoiceRequest, VoiceSynthesizer
from engine.audio.sfx import SFX_RECORD, plan_sfx
from engine.brain.gemini import API_KEY_ENVS, GeminiClient, GeminiWriterError
from engine.brain.ollama import OllamaClient, OllamaError
from engine.brain.spoken import SpokenTextError, spoken_text
from engine.brain.stub import PreparedScriptClient, StubScriptClient
from engine.brain.writing import ScriptWriter, WritingFailed, script_text
from engine.config import load_default_brief
from engine.contracts import (
    EDL,
    AccountId,
    ApprovalDecision,
    ElementDecision,
    ElementKind,
    RunManifest,
    StageName,
    StageResult,
    StageStatus,
    Storyboard,
    StoryboardShot,
    StrictModel,
    SubtitleCue,
)
from engine.edit.render import MediaError, media_seconds, render_edl
from engine.lock import RunLockedError, run_lock
from engine.orchestrator.timing import (
    beats_without_shots,
    estimate_seconds,
    publish_cut,
    publish_seconds,
    test_clip,
)
from engine.preflight import PreflightError, check_live_secrets
from engine.qa.gates import run_quality_gates
from engine.stages import (
    MANIFEST_NAME,
    StageOutcome,
    StageRunner,
    build_provenance,
    load_manifest,
    now,
    run_stages,
    write_manifest,
)
from engine.validation import load_script_constraints
from engine.visuals.checks import check_shot
from engine.visuals.references import (
    REFERENCES_NAME,
    CloudflareReferenceProvider,
    ReferenceError,
    ReferenceImage,
    ReferenceProvider,
    StubReferenceProvider,
    ensure_references,
    references_for_shot,
)
from engine.visuals.shots import (
    ReactorProvider,
    ShotError,
    ShotProvider,
    ShotRequest,
    ShotResult,
    StubShotProvider,
)
from engine.visuals.style import StyleIsolationError
from engine.visuals.upscale import (
    TARGET_HEIGHT,
    TARGET_WIDTH,
    UpscaleError,
    Upscaler,
    build_upscaler,
    needs_upscale,
)

REQUEST_NAME = "pipeline_request.json"
SCRIPT_NAME = "script.json"
STORYBOARD_NAME = "storyboard.json"
EDL_NAME = "edl.json"
CUES_NAME = "cues.json"
AUDIO_NAME = "voice.wav"
MASTERED_NAME = "voice_mastered.wav"
SHOTS_NAME = "shots.json"
SHOTS_DIR = "shots"
VIDEO_NAME = "final.mp4"
QUALITY_NAME = "quality.json"
DELIVERY_NAME = "delivery.json"

STAGES: tuple[StageName, ...] = (
    StageName.SCRIPT,
    StageName.DIRECTION,
    StageName.VOICE,
    StageName.GENERATION,
    StageName.EDIT,
    StageName.QUALITY,
    StageName.APPROVAL,
    StageName.DELIVERY,
)


class PipelineError(RuntimeError):
    """The request cannot run against the state in the output directory."""


class PipelineRequest(StrictModel):
    account: AccountId = AccountId.PSYCHOLOGY
    output_dir: pathlib.Path
    run_id: str = Field(default="pipeline-local", min_length=4, max_length=120)
    brief: str | None = Field(default=None, min_length=8, max_length=4000)
    # None = publish run that follows the narration (60-120 s); 5-8 = technical test clip.
    duration_seconds: float | None = Field(default=None, ge=5, le=8)
    offline: bool = True
    allow_fallback: bool = False
    approval: str = Field(default="approved", pattern="^(approved|rejected)$")
    rejection_reason: str = (
        "The local stub rejected this cut to prove the gate records a written reason."
    )
    references: bool = True
    upscaler: str = Field(default="auto", pattern="^(auto|realesrgan|ffmpeg|none)$")
    # auto: stub offline; live prefers Gemini and uses Ollama only when OLLAMA_BASE_URL is
    # set. gemini/stub/file let a live run skip Ollama, which no Actions runner hosts.
    script_mode: str = Field(default="auto", pattern="^(auto|gemini|ollama|stub|file)$")
    script_file: str | None = None
    resume: bool = True
    preset: str = Field(default="veryfast", min_length=1, max_length=20)

    @model_validator(mode="after")
    def the_script_file_matches_the_mode(self) -> PipelineRequest:
        if self.script_mode == "file" and not self.script_file:
            raise ValueError("script_mode 'file' needs script_file")
        if self.script_mode != "file" and self.script_file:
            raise ValueError(f"script_file is only read when script_mode is 'file', not {self.script_mode!r}")
        return self


@dataclass
class PipelineContext:
    request: PipelineRequest
    script_client: Any
    voice: VoiceSynthesizer
    shots: ShotProvider
    approvals: ApprovalChannel
    references_provider: ReferenceProvider
    upscaler: Upscaler | None = None
    approval_timeout: float = 900.0

    @property
    def output(self) -> pathlib.Path:
        return self.request.output_dir


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_cues(path: pathlib.Path) -> list[SubtitleCue]:
    return [SubtitleCue.model_validate(entry) for entry in _read_json(path)]


def _write_json(path: pathlib.Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def resolve_brief(request: PipelineRequest) -> str:
    """The brief a run writes from: the one it was given, or the account's own default.

    The default lives in `config/accounts/<account>.yaml`, so an empty `--brief` can
    never hand one account the other's idea.
    """
    explicit = (request.brief or "").strip()
    return explicit if explicit else load_default_brief(request.account)


def _gemini_key_available() -> bool:
    return any(str(os.environ.get(name) or "").strip() for name in API_KEY_ENVS)


def build_script_client(request: PipelineRequest) -> Any:
    """Prepared file, deterministic stub, Gemini, or the local Ollama server.

    `auto` keeps a local run on the stub and, live, prefers the Gemini key when one is
    present; Ollama becomes the writer only when OLLAMA_BASE_URL was set deliberately.
    """
    mode = request.script_mode
    if mode == "file":
        return PreparedScriptClient(request.script_file)
    if mode == "gemini":
        return GeminiClient()
    if mode == "ollama":
        return OllamaClient()
    if mode == "stub" or request.offline:
        return StubScriptClient(account=request.account)
    if _gemini_key_available():
        return GeminiClient()
    if os.environ.get("OLLAMA_BASE_URL"):
        return OllamaClient()
    return GeminiClient()


def build_references_provider(request: PipelineRequest) -> ReferenceProvider:
    """Live runs draw references from Workers AI; local runs stay on the stub."""
    if request.offline:
        return StubReferenceProvider()
    return CloudflareReferenceProvider()


def _failed(stage: StageName, error: str) -> StageOutcome:
    return StageOutcome(result=StageResult(stage=stage, status=StageStatus.FAILED, error=error))


def _beat_fields(account: AccountId) -> list[str]:
    spoken = load_script_constraints(account).spoken_fields
    picks = (spoken[0], spoken[len(spoken) // 2], spoken[-1])
    return list(dict.fromkeys(picks))


def _writer_metrics(ctx: PipelineContext) -> dict[str, Any]:
    """The mode, the writer, and whatever the provider reported about the call it made."""
    metrics: dict[str, Any] = {
        "script_mode": ctx.request.script_mode,
        "writer": getattr(ctx.script_client, "model", "unknown"),
    }
    telemetry = getattr(ctx.script_client, "telemetry", None)
    if isinstance(telemetry, Mapping):
        metrics.update({key: value for key, value in telemetry.items() if value is not None})
    return metrics


def _stage_script(ctx: PipelineContext) -> StageOutcome:
    stage = StageName.SCRIPT
    try:
        draft = ScriptWriter(ctx.script_client, account=ctx.request.account).write(
            resolve_brief(ctx.request)
        )
    except (WritingFailed, OllamaError, GeminiWriterError) as exc:
        hint = (
            " (no Ollama server? use --script-mode stub, or --script-mode file --script-file <path>)"
            if ctx.request.script_mode in ("auto", "ollama")
            else ""
        )
        return _failed(stage, f"writing failed: {exc}{hint}")
    script = {key: value for key, value in draft.script.items() if key != "length_warnings"}
    if draft.length_warnings:
        script["length_warnings"] = list(draft.length_warnings)
    _write_json(ctx.output / SCRIPT_NAME, script)
    metrics = {
        "attempts": draft.attempts,
        "script_words": len(script_text(draft.script).split()),
        "seconds": draft.elapsed_seconds,
        **_writer_metrics(ctx),
    }
    if draft.length_warnings:
        metrics["length_warnings"] = " | ".join(draft.length_warnings)
        metrics["length_warning_count"] = len(draft.length_warnings)
    return StageOutcome(
        result=StageResult(
            stage=stage,
            status=StageStatus.COMPLETED,
            artifacts=[SCRIPT_NAME],
            metrics=metrics,
        ),
        artifacts=[SCRIPT_NAME],
    )


def _spoken_text(script: Mapping[str, Any], account: AccountId) -> str:
    """The narration handed to the voice: spoken fields only, no labels or directions."""
    try:
        return spoken_text(script, account)
    except SpokenTextError as exc:
        raise PipelineError(str(exc)) from exc


def _write_direction(ctx: PipelineContext, total: float) -> tuple[list[str], int, int]:
    """Write storyboard, EDL and cues for a timeline of `total` seconds."""
    account = ctx.request.account
    script = _read_json(ctx.output / SCRIPT_NAME)
    spoken_fields = load_script_constraints(account).spoken_fields
    if ctx.request.duration_seconds is None:
        fields = spoken_fields
        plan, captions = publish_cut(script, fields, total, account=account)
    else:
        fields = _beat_fields(account)
        plan, captions = test_clip(script, fields, total, account=account)
    uncovered = beats_without_shots(script, fields, plan)
    if uncovered:
        raise PipelineError(
            "direction left spoken beats without a shot of their own ("
            + ", ".join(uncovered)
            + "); every paragraph needs one independent shot, references or not"
        )

    shots, elements = [], []
    for index, shot in enumerate(plan):
        shots.append(
            StoryboardShot(
                index=index, name=shot.name, prompt=shot.prompt, duration_seconds=shot.duration
            )
        )
        path = ctx.output / SHOTS_DIR / f"{shot.name}.mp4"
        elements.append(
            ElementDecision(
                kind=ElementKind.VIDEO,
                name=shot.name,
                why=f"Carries the {shot.beat.replace('_', ' ')} beat with its own generated frame.",
                narrative_function=shot.beat,
                start_seconds=shot.start,
                duration_seconds=shot.duration,
                parameters={"path": str(path), "fit": "cover"},
            )
        )
    cues = [
        SubtitleCue(index=index, start_seconds=cap.start, end_seconds=cap.end, text=cap.text)
        for index, cap in enumerate(captions)
    ]

    storyboard = Storyboard(
        account=account,
        shots=shots,
        continuity_notes="Generated shots follow the narration, cut in order with no gaps.",
    )
    last = plan[-1]
    edl = EDL(
        account=account,
        elements=elements,
        total_duration_seconds=round(last.start + last.duration, 3),
    )
    _write_json(ctx.output / STORYBOARD_NAME, storyboard.model_dump(mode="json"))
    _write_json(ctx.output / EDL_NAME, edl.model_dump(mode="json"))
    _write_json(ctx.output / CUES_NAME, [cue.model_dump(mode="json") for cue in cues])
    return [STORYBOARD_NAME, EDL_NAME, CUES_NAME], len(shots), len(cues)


def _timeline_seconds(ctx: PipelineContext) -> float:
    return float(_read_json(ctx.output / EDL_NAME)["total_duration_seconds"])


def _planned_seconds(ctx: PipelineContext, text: str) -> float:
    return ctx.request.duration_seconds or estimate_seconds(len(text.split()))


def _stage_direction(ctx: PipelineContext) -> StageOutcome:
    script = _read_json(ctx.output / SCRIPT_NAME)
    text = _spoken_text(script, ctx.request.account)
    artifacts, shots, cues = _write_direction(ctx, _planned_seconds(ctx, text))
    return StageOutcome(
        result=StageResult(
            stage=StageName.DIRECTION,
            status=StageStatus.COMPLETED,
            artifacts=artifacts,
            metrics={"shots": shots, "cues": cues},
        ),
        artifacts=artifacts,
    )


def _stage_voice(ctx: PipelineContext) -> StageOutcome:
    stage = StageName.VOICE
    script = _read_json(ctx.output / SCRIPT_NAME)
    text = _spoken_text(script, ctx.request.account)
    request = VoiceRequest(
        account=ctx.request.account,
        text=text,
        output_path=ctx.output / AUDIO_NAME,
        seconds=_planned_seconds(ctx, text),
    )
    try:
        synthesis: SynthesisResult = ctx.voice.synthesize(request)
        master = master_audio(ctx.output / AUDIO_NAME, ctx.output / MASTERED_NAME)
        if ctx.request.duration_seconds is None:
            # The voice is the clock: recut the timeline to what was actually spoken.
            _write_direction(ctx, publish_seconds(ctx.output / MASTERED_NAME))
    except (VoiceError, MediaError) as exc:
        return _failed(stage, f"voice failed: {exc}")
    artifacts = [AUDIO_NAME, MASTERED_NAME]
    return StageOutcome(
        result=StageResult(
            stage=stage,
            status=StageStatus.COMPLETED,
            artifacts=artifacts,
            metrics={
                "engine": synthesis.engine,
                "model": synthesis.model or "unknown",
                "attempts": synthesis.attempts,
                "fallback": synthesis.engine != "gemini_tts",
                "fallback_reason": synthesis.fallback_reason or "",
                "lufs_after": master.lufs_after,
                "master_mode": master.mode,
                "duration_seconds": _timeline_seconds(ctx),
            },
        ),
        artifacts=artifacts,
    )


REUSE_DURATION_TOLERANCE_SECONDS = 0.35


def _prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _shot_record(path: pathlib.Path) -> dict[str, Any] | None:
    """The sidecar written beside a paid shot: its own proof of what it is."""
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return None
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) else None


def _write_shot_record(path: pathlib.Path, result: ShotResult, shot: Any) -> None:
    """Record a paid shot next to itself, so a crash later in the stage cannot orphan it."""
    _write_json(
        path.with_suffix(".json"),
        {**result.model_dump(mode="json"), "prompt_sha256": _prompt_digest(shot.prompt)},
    )


def _reusable_shot(
    path: pathlib.Path,
    shot: Any,
    *,
    upscaler: Upscaler | None = None,
) -> ShotResult | None:
    """A shot already on disk that passed its checks: never pay to render it twice.

    The sidecar beside the clip is the record, not `shots.json`: a run that dies at shot 12
    never writes `shots.json`, and eleven paid files would otherwise be orphaned. Reuse needs
    the same prompt and duration, and a file still below the master size is regenerated
    rather than kept at the pre-upscale size.
    """
    record = _shot_record(path)
    if record is None or not path.is_file():
        return None
    if record.pop("prompt_sha256", None) != _prompt_digest(shot.prompt):
        return None
    check = check_shot(str(path))
    if not check.ok:
        return None
    if upscaler is not None and check.width is not None and check.height is not None:
        if needs_upscale(check.width, check.height, (TARGET_WIDTH, TARGET_HEIGHT)):
            return None
    try:
        recorded = ShotResult.model_validate({**record, "path": str(path), "check": check})
    except ValueError:
        return None
    if abs(recorded.duration_seconds - float(shot.duration_seconds)) > REUSE_DURATION_TOLERANCE_SECONDS:
        return None
    return recorded.model_copy(update={"path": str(path), "check": check, "reused": True})


def _stage_generation(ctx: PipelineContext) -> StageOutcome:
    stage = StageName.GENERATION
    storyboard = Storyboard.model_validate(_read_json(ctx.output / STORYBOARD_NAME))

    references: list[ReferenceImage] = []
    if ctx.request.references:
        try:
            references = ensure_references(
                storyboard, output_dir=ctx.output, provider=ctx.references_provider
            )
        except (ReferenceError, MediaError) as exc:
            return _failed(stage, f"references failed: {exc}")

    (ctx.output / SHOTS_DIR).mkdir(parents=True, exist_ok=True)
    results: list[ShotResult] = []
    upscaled = 0
    reused = 0
    for shot in storyboard.shots:
        path = ctx.output / SHOTS_DIR / f"{shot.name}.mp4"
        kept = (
            _reusable_shot(path, shot, upscaler=ctx.upscaler) if ctx.request.resume else None
        )
        if kept is not None:
            reused += 1
            results.append(kept)
            continue
        request = ShotRequest(
            account=ctx.request.account,
            shot_id=shot.name,
            prompt=shot.prompt,
            duration_seconds=shot.duration_seconds,
            output_path=path,
            references=references_for_shot(references, shot.name),
        )
        try:
            result = ctx.shots.generate(request)
            upscale = ctx.upscaler.upscale(result.path) if ctx.upscaler is not None else None
            if upscale is not None and upscale.upscaled:
                upscaled += 1
            # The master shape is proven here, after the HD lift, never before it.
            update: dict[str, Any] = {"check": check_shot(result.path)}
            if upscale is not None:
                update["upscale"] = upscale
            result = result.model_copy(update=update)
        except (ShotError, MediaError, UpscaleError, StyleIsolationError) as exc:
            return _failed(stage, f"shot {shot.name} failed: {exc}")
        _write_shot_record(path, result, shot)
        results.append(result)

    _write_json(ctx.output / SHOTS_NAME, [result.model_dump(mode="json") for result in results])
    rejected = [
        f"{result.shot_id}: {'; '.join(result.check.issues)}"
        for result in results
        if not result.check.ok
    ]
    if rejected:
        return _failed(stage, "shot checks failed: " + "; ".join(rejected))

    artifacts = [SHOTS_NAME, *(f"{SHOTS_DIR}/{result.shot_id}.mp4" for result in results)]
    if references:
        artifacts.insert(1, REFERENCES_NAME)
    # Only shots this run paid for: a reused file's cost belongs to the run that made it.
    spent = sum(result.estimated_usd or 0.0 for result in results if not result.reused)
    warnings = sum(len(result.warnings) for result in results)
    refits = [result.fit for result in results if result.fit is not None]
    models: dict[str, int] = {}
    for result in results:
        models[result.model or "unknown"] = models.get(result.model or "unknown", 0) + 1
    fallbacks = [
        f"{result.shot_id}: {result.fallback_reason}"
        for result in results
        if result.fallback_reason
    ]
    return StageOutcome(
        result=StageResult(
            stage=stage,
            status=StageStatus.COMPLETED,
            artifacts=artifacts,
            metrics={
                "shots": len(results),
                "provider": ctx.shots.name,
                "references": len(references),
                "upscaled": upscaled,
                "spent_usd": round(spent, 4),
                # Shots kept from disk, and frames resized because the session changed
                # its own frame size mid-shot: both explain a run nobody re-watched.
                "reused": reused,
                "refit_shots": len(refits),
                "refit_frames": sum(fit.frames_resized for fit in refits),
                "refit_sizes": json.dumps(
                    sorted({size for fit in refits for size in fit.from_sizes})
                ),
                "skipped_references": sum(len(result.skipped_references) for result in results),
                "reference_warnings": warnings,
                # The model each shot really ran on, and any capacity switch, travel with
                # the manifest exactly as they do in shots.json.
                "models": json.dumps(models, sort_keys=True),
                "model_fallbacks": len(fallbacks),
                "fallback_reasons": json.dumps(fallbacks),
            },
        ),
        artifacts=artifacts,
    )


def _stage_edit(ctx: PipelineContext) -> StageOutcome:
    stage = StageName.EDIT
    edl = EDL.model_validate(_read_json(ctx.output / EDL_NAME))
    if edl.account is not ctx.request.account:
        return _failed(
            stage,
            f"edl.json belongs to {edl.account.value}, not {ctx.request.account.value}; "
            "editing across accounts is refused",
        )
    cues = _read_cues(ctx.output / CUES_NAME)
    boundaries = [
        element.start_seconds
        for element in edl.elements[1:]
        if element.start_seconds is not None
    ]
    music = select_music(
        ctx.request.account.value, output_dir=ctx.output, offline=ctx.request.offline
    )
    sfx_plan = plan_sfx(
        ctx.request.account.value,
        output_dir=ctx.output,
        requested=[("impact", 0.35), *(("whoosh", boundary) for boundary in boundaries)],
        offline=ctx.request.offline,
    )
    try:
        render = render_edl(
            edl,
            cues,
            ctx.output / MASTERED_NAME,
            ctx.output / VIDEO_NAME,
            preset=ctx.request.preset,
            music_path=music.asset.path if music.asset is not None else None,
            music_gain_db=music.gain_db,
            music_fade_in=music.fade_in_seconds,
            music_fade_out=music.fade_out_seconds,
            music_ducking=music.ducking,
            sfx=[(cue.path, cue.at_seconds, cue.gain_db) for cue in sfx_plan.cues],
        )
    except MediaError as exc:
        return _failed(stage, f"edit failed: {exc}")
    artifacts = [VIDEO_NAME, pathlib.Path(render.subtitle_path).name, MUSIC_RECORD, SFX_RECORD]
    return StageOutcome(
        result=StageResult(
            stage=stage,
            status=StageStatus.COMPLETED,
            artifacts=artifacts,
            metrics={
                "duration_seconds": render.duration_seconds,
                "audio_seconds": render.audio_seconds,
                "elements": render.elements,
                "cues": render.cues,
                "transitions": render.transitions,
                "music": music.status,
                "music_license": music.asset.license if music.asset is not None else "",
                "music_reason": music.reason or "",
                "sfx": render.sfx,
                "sfx_skipped": len(sfx_plan.skipped),
                "sfx_skipped_reasons": json.dumps(sfx_plan.skipped[:4]),
            },
        ),
        artifacts=artifacts,
    )


def _mastered_seconds(ctx: PipelineContext) -> float:
    """The narration's real length, tail included; the master is never shorter than it."""
    path = ctx.output / MASTERED_NAME
    return round(media_seconds(path), 3) if path.is_file() else _timeline_seconds(ctx)


def _stage_quality(ctx: PipelineContext) -> StageOutcome:
    stage = StageName.QUALITY
    report = run_quality_gates(
        ctx.output / VIDEO_NAME,
        expected_duration=max(_timeline_seconds(ctx), _mastered_seconds(ctx)),
        intentional_tail_seconds=TAIL_PAD_SECONDS,
    )
    _write_json(ctx.output / QUALITY_NAME, report.model_dump(mode="json"))
    metrics: dict[str, float | int | str | bool] = {"checks": len(report.checks)}
    if report.loudness is not None:
        metrics["loudness_lufs"] = report.loudness.integrated_lufs
        metrics["true_peak_dbtp"] = report.loudness.true_peak_dbtp
    if not report.ok:
        return StageOutcome(
            result=StageResult(
                stage=stage,
                status=StageStatus.FAILED,
                artifacts=[QUALITY_NAME],
                metrics=metrics,
                error="; ".join(report.failures),
            ),
            artifacts=[QUALITY_NAME],
        )
    return StageOutcome(
        result=StageResult(
            stage=stage,
            status=StageStatus.COMPLETED,
            artifacts=[QUALITY_NAME],
            metrics=metrics,
        ),
        artifacts=[QUALITY_NAME],
    )


def _stage_approval(ctx: PipelineContext) -> StageOutcome:
    stage = StageName.APPROVAL
    previous = latest_approval(ctx.output, ctx.request.run_id)
    if previous is not None and previous.decision is ApprovalDecision.APPROVED:
        return StageOutcome(
            result=StageResult(
                stage=stage,
                status=StageStatus.COMPLETED,
                artifacts=[APPROVALS_NAME],
                metrics={"decision": "approved", "replayed": True, "approver": previous.approver},
            ),
            artifacts=[APPROVALS_NAME],
        )

    quality = _read_json(ctx.output / QUALITY_NAME)
    video = ctx.output / VIDEO_NAME
    request = ApprovalRequest(
        run_id=ctx.request.run_id,
        account=ctx.request.account,
        summary=(
            f"{ctx.request.account.value}: {_timeline_seconds(ctx):.0f}s vertical master "
            f"ready for approval"
        ),
        video_path=video,
        quality={
            "ok": bool(quality.get("ok")),
            "checks": len(quality.get("checks", [])),
        },
        duration_seconds=_mastered_seconds(ctx),
        size_bytes=video.stat().st_size if video.is_file() else None,
    )
    try:
        event = ctx.approvals.request(request, timeout=ctx.approval_timeout)
    except ApprovalError as exc:
        return _failed(stage, f"approval failed: {exc}")
    record_approval(ctx.output, event)
    if event.decision is ApprovalDecision.REJECTED:
        return _failed(stage, f"approval rejected: {event.note}")

    return StageOutcome(
        result=StageResult(
            stage=stage,
            status=StageStatus.COMPLETED,
            artifacts=[APPROVALS_NAME],
            metrics={"decision": "approved", "replayed": False, "approver": event.approver},
        ),
        artifacts=[APPROVALS_NAME],
    )


def _stage_delivery(ctx: PipelineContext) -> StageOutcome:
    stage = StageName.DELIVERY
    required = (VIDEO_NAME, QUALITY_NAME, APPROVALS_NAME, SCRIPT_NAME)
    missing = [name for name in required if not (ctx.output / name).is_file()]
    if missing:
        return _failed(stage, f"delivery is missing {', '.join(missing)}")
    approved = [
        event
        for event in load_approvals(ctx.output)
        if event.run_id == ctx.request.run_id
        and event.decision is ApprovalDecision.APPROVED
        and (event.account is None or event.account is ctx.request.account)
    ]
    if not approved:
        return _failed(
            stage,
            "delivery needs an approved event for this run and account in approvals.jsonl",
        )

    _write_json(
        ctx.output / DELIVERY_NAME,
        {
            "run_id": ctx.request.run_id,
            "account": ctx.request.account.value,
            "video": VIDEO_NAME,
            "approved_by": approved[-1].approver,
            "approved_at": approved[-1].decided_at.isoformat(),
            "duration_seconds": (
                round(media_seconds(ctx.output / VIDEO_NAME), 3)
                if (ctx.output / VIDEO_NAME).is_file()
                else _timeline_seconds(ctx)
            ),
        },
    )
    return StageOutcome(
        result=StageResult(
            stage=stage,
            status=StageStatus.COMPLETED,
            artifacts=[DELIVERY_NAME],
            metrics={"approvals": len(load_approvals(ctx.output))},
        ),
        artifacts=[DELIVERY_NAME],
    )


_RUNNERS = {
    StageName.SCRIPT: _stage_script,
    StageName.DIRECTION: _stage_direction,
    StageName.VOICE: _stage_voice,
    StageName.GENERATION: _stage_generation,
    StageName.EDIT: _stage_edit,
    StageName.QUALITY: _stage_quality,
    StageName.APPROVAL: _stage_approval,
    StageName.DELIVERY: _stage_delivery,
}


def _echo(request: PipelineRequest) -> dict[str, Any]:
    return {
        "account": request.account.value,
        "run_id": request.run_id,
        "brief": resolve_brief(request),
        "brief_source": "request" if (request.brief or "").strip() else "account_default",
        "duration_seconds": request.duration_seconds,
        "offline": request.offline,
        "references": request.references,
        "upscaler": request.upscaler,
        "script_mode": request.script_mode,
        "script_file": request.script_file,
    }


def _check_request_echo(request: PipelineRequest, output: pathlib.Path) -> None:
    path = output / REQUEST_NAME
    echo = _echo(request)
    if not path.is_file():
        _write_json(path, echo)
        return
    recorded = _read_json(path)
    differing = [key for key, value in echo.items() if recorded.get(key) != value]
    if differing:
        raise PipelineError(
            f"{REQUEST_NAME} was built with different {', '.join(differing)}; "
            "use --no-resume or a new --run-id"
        )


def _build_approvals(request: PipelineRequest) -> ApprovalChannel:
    if not request.offline:
        return TelegramApprovalChannel()
    if request.approval == ApprovalDecision.REJECTED.value:
        if len(request.rejection_reason.split()) < 3:
            raise PipelineError("rejection_reason needs at least three words for the audit log")
        return StubApprovalChannel([(ApprovalDecision.REJECTED.value, request.rejection_reason)])
    return StubApprovalChannel([(ApprovalDecision.APPROVED.value, None)])


def _live_preflight(request: PipelineRequest) -> None:
    """A live run checks every key up front, so a later stage cannot fail after a spend."""
    try:
        check_live_secrets(references=request.references)
    except PreflightError as exc:
        raise PipelineError(str(exc)) from exc


def _stage_failed_notice(ctx: PipelineContext, stage: StageName, outcome: StageOutcome) -> None:
    """A failure is announced to the owner; an alert never changes the outcome."""
    error = outcome.result.error or "no error recorded"
    notified = notify_stage_failure(
        run_id=ctx.request.run_id,
        account=ctx.request.account.value,
        stage=stage.value,
        error=error,
    )
    outcome.result.metrics["failure_alerted"] = bool(notified)


def run_pipeline(
    request: PipelineRequest,
    *,
    script_client: Any = None,
    voice: VoiceSynthesizer | None = None,
    shots: ShotProvider | None = None,
    approvals: ApprovalChannel | None = None,
    references_provider: ReferenceProvider | None = None,
    upscaler: Upscaler | None = None,
    approval_timeout: float = 900.0,
) -> dict[str, Any]:
    """Preflight a live run, take the run lock, then run every stage."""
    if not request.offline and request.script_mode == "stub":
        raise PipelineError(
            "a live run cannot use --script-mode stub: the stub writes filler words and every "
            "later stage would spend real credit on them; choose --script-mode gemini or file"
        )
    if not request.offline:
        _live_preflight(request)
    try:
        with run_lock(request.output_dir):
            return _execute(
                request,
                script_client=script_client,
                voice=voice,
                shots=shots,
                approvals=approvals,
                references_provider=references_provider,
                upscaler=upscaler,
                approval_timeout=approval_timeout,
            )
    except RunLockedError as exc:
        raise PipelineError(str(exc)) from exc


def _execute(
    request: PipelineRequest,
    *,
    script_client: Any = None,
    voice: VoiceSynthesizer | None = None,
    shots: ShotProvider | None = None,
    approvals: ApprovalChannel | None = None,
    references_provider: ReferenceProvider | None = None,
    upscaler: Upscaler | None = None,
    approval_timeout: float = 900.0,
) -> dict[str, Any]:
    """Run every stage; offline by default, resumable from the manifest."""
    output = request.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _check_request_echo(request, output)

    if script_client is None:
        script_client = build_script_client(request)
    if voice is None:
        voice = VoiceSynthesizer(offline=request.offline, allow_fallback=request.allow_fallback)
    if shots is None:
        shots = (
            StubShotProvider(preset=request.preset) if request.offline else ReactorProvider()
        )
    if approvals is None:
        approvals = _build_approvals(request)
    if references_provider is None:
        references_provider = build_references_provider(request)
    if upscaler is None:
        upscaler = build_upscaler(request.upscaler)

    ctx = PipelineContext(
        request=request,
        script_client=script_client,
        voice=voice,
        shots=shots,
        approvals=approvals,
        references_provider=references_provider,
        upscaler=upscaler,
        approval_timeout=approval_timeout,
    )

    manifest_path = output / MANIFEST_NAME
    manifest = load_manifest(manifest_path) if request.resume else None
    resumed = manifest is not None
    if manifest is not None:
        if manifest.account is not request.account:
            raise PipelineError(
                f"{manifest_path} belongs to {manifest.account.value}, not {request.account.value}"
            )
        if manifest.run_id != request.run_id:
            raise PipelineError(
                f"{manifest_path} belongs to run {manifest.run_id!r}, not {request.run_id!r}"
            )
    else:
        manifest = RunManifest(
            run_id=request.run_id,
            account=request.account,
            created_at=now(),
            provenance=build_provenance(),
            resumable=True,
            resume_from=STAGES[0],
        )
        write_manifest(manifest_path, manifest)

    def bind(stage: StageName) -> StageRunner:
        def runner(_output: pathlib.Path) -> StageOutcome:
            try:
                outcome = _RUNNERS[stage](ctx)
            except Exception as exc:  # noqa: BLE001 - an escaping bug must still be recorded
                outcome = _failed(stage, f"{type(exc).__name__}: {exc}")
            if outcome.result.status is StageStatus.FAILED and not request.offline:
                _stage_failed_notice(ctx, stage, outcome)
            return outcome

        return runner

    outcome = run_stages(
        manifest=manifest,
        manifest_path=manifest_path,
        output=output,
        stages=STAGES,
        runners={stage: bind(stage) for stage in STAGES},
    )
    summary: dict[str, Any] = {
        "ok": outcome["ok"],
        "run_id": manifest.run_id,
        "account": request.account.value,
        "output_dir": str(output),
        "video": str(output / VIDEO_NAME),
        "offline": request.offline,
        "resumed": resumed,
        "skipped_stages": outcome["skipped_stages"],
        "waiting_approval": outcome["waiting_approval"],
        "stages": {
            stage.value: (
                manifest.stages[stage].status.value if stage in manifest.stages else "pending"
            )
            for stage in STAGES
        },
        "manifest": str(manifest_path),
    }
    if not outcome["ok"]:
        summary["failed_stage"] = outcome["failed_stage"]
        summary["error"] = outcome["error"]
    return summary
