"""Resumable stage machinery shared by the slice demo and the full pipeline.

One loop owns the manifest contract: a completed stage is skipped only while
its artifacts still exist, re-running a stage drops every later stage, and a
stage that waits on a human keeps `resume_from` pointing at itself.
"""

from __future__ import annotations

import pathlib
import socket
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import Field

from engine.config import load_models_config, load_quality_gates_config, load_voices_config
from engine.contracts import (
    Provenance,
    RunManifest,
    StageName,
    StageResult,
    StageStatus,
    StrictModel,
)
from engine.events import record_event, write_atomic, write_status

MANIFEST_NAME = "run_manifest.json"


def now() -> datetime:
    return datetime.now(UTC)


def code_version() -> str:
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


def build_provenance() -> Provenance:
    """Provenance every run records: code, config versions, pinned models, seed, host."""
    models = load_models_config()
    voices = load_voices_config()
    quality = load_quality_gates_config()
    return Provenance(
        code_version=code_version(),
        config_versions={
            "models": models["schema_version"],
            "voices": voices["schema_version"],
            "quality_gates": quality["schema_version"],
        },
        models={"writer": models["selected"]["writer"]},
        seed=0,
        started_at=now(),
        host=socket.gethostname(),
    )

StageRunner = Callable[[pathlib.Path], "StageOutcome"]


class StageOutcome(StrictModel):
    result: StageResult
    artifacts: list[str] = Field(default_factory=list)


def write_manifest(path: pathlib.Path, manifest: RunManifest) -> None:
    """Validate before writing: an inconsistent manifest never reaches disk."""
    validated = RunManifest.model_validate(manifest.model_dump())
    write_atomic(path, validated.model_dump_json(indent=2) + "\n")


def load_manifest(path: pathlib.Path) -> RunManifest | None:
    if not path.is_file():
        return None
    return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))


def stage_is_done(manifest: RunManifest, stage: StageName, output: pathlib.Path) -> bool:
    result = manifest.stages.get(stage)
    if result is None or result.status is not StageStatus.COMPLETED:
        return False
    return all((output / artifact).is_file() for artifact in result.artifacts)


def _stage_event(
    stage: StageName,
    result: StageResult,
    *,
    run_id: str,
    status: str,
) -> dict[str, Any]:
    return {
        "ts": now().isoformat(),
        "run_id": run_id,
        "stage": stage.value,
        "status": status,
        "started_at": result.started_at.isoformat() if result.started_at else None,
        "finished_at": result.finished_at.isoformat() if result.finished_at else None,
        "duration_seconds": result.duration_seconds,
        "error": result.error,
        "artifacts": list(result.artifacts),
        "metrics": dict(result.metrics),
    }


def _status_document(
    manifest: RunManifest,
    *,
    output: pathlib.Path,
    stage: StageName | None,
    state: str,
) -> dict[str, Any]:
    durations = [
        result.duration_seconds
        for result in manifest.stages.values()
        if result.duration_seconds is not None
    ]
    return {
        "run_id": manifest.run_id,
        "account": manifest.account.value,
        "state": state,
        "current_stage": stage.value if stage else None,
        "resume_from": manifest.resume_from.value if manifest.resume_from else None,
        "updated_at": now().isoformat(),
        "created_at": manifest.created_at.isoformat(),
        "elapsed_seconds": round(sum(durations), 3),
        "stages": {
            name.value: {
                "status": result.status.value,
                "duration_seconds": result.duration_seconds,
                "error": result.error,
                "metrics": dict(result.metrics),
            }
            for name, result in manifest.stages.items()
        },
        "approvals": _approval_count(output),
    }


def _approval_count(output: pathlib.Path) -> int:
    path = pathlib.Path(output) / "approvals.jsonl"
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def run_stages(
    *,
    manifest: RunManifest,
    manifest_path: pathlib.Path,
    output: pathlib.Path,
    stages: Sequence[StageName],
    runners: Mapping[StageName, StageRunner],
) -> dict[str, Any]:
    skipped: list[str] = []
    output = pathlib.Path(output)
    write_status(output, _status_document(manifest, output=output, stage=None, state="running"))
    for index, stage in enumerate(stages):
        if stage_is_done(manifest, stage, output):
            skipped.append(stage.value)
            record_event(
                output,
                {"ts": now().isoformat(), "run_id": manifest.run_id, "stage": stage.value,
                 "status": "skipped"},
            )
            continue

        started = now()
        outcome = runners[stage](output)
        finished = now()
        result = outcome.result.model_copy(
            update={
                "started_at": started,
                "finished_at": finished,
                "duration_seconds": round((finished - started).total_seconds(), 3),
            }
        )
        outcome = outcome.model_copy(update={"result": result})
        for later in stages[index + 1 :]:
            manifest.stages.pop(later, None)
        manifest.stages[stage] = result

        waiting = result.status is StageStatus.WAITING_APPROVAL
        next_stage = stages[index + 1] if index + 1 < len(stages) else None
        manifest.resumable = waiting or next_stage is not None
        manifest.resume_from = stage if waiting else next_stage
        write_manifest(manifest_path, manifest)
        record_event(
            output,
            _stage_event(stage, result, run_id=manifest.run_id, status=result.status.value),
        )

        if result.status is StageStatus.FAILED:
            write_status(output, _status_document(manifest, output=output, stage=stage, state="failed"))
            return {
                "ok": False,
                "failed_stage": stage.value,
                "error": result.error,
                "waiting_approval": False,
                "skipped_stages": skipped,
            }
        if waiting:
            write_status(
                output,
                _status_document(manifest, output=output, stage=stage, state="waiting_approval"),
            )
            return {
                "ok": False,
                "failed_stage": None,
                "error": None,
                "waiting_approval": True,
                "skipped_stages": skipped,
            }
        write_status(output, _status_document(manifest, output=output, stage=stage, state="running"))

    write_status(output, _status_document(manifest, output=output, stage=None, state="completed"))
    return {"ok": True, "failed_stage": None, "error": None, "waiting_approval": False,
            "skipped_stages": skipped}
