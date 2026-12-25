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
    path.write_text(validated.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_manifest(path: pathlib.Path) -> RunManifest | None:
    if not path.is_file():
        return None
    return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))


def stage_is_done(manifest: RunManifest, stage: StageName, output: pathlib.Path) -> bool:
    result = manifest.stages.get(stage)
    if result is None or result.status is not StageStatus.COMPLETED:
        return False
    return all((output / artifact).is_file() for artifact in result.artifacts)


def run_stages(
    *,
    manifest: RunManifest,
    manifest_path: pathlib.Path,
    output: pathlib.Path,
    stages: Sequence[StageName],
    runners: Mapping[StageName, StageRunner],
) -> dict[str, Any]:
    skipped: list[str] = []
    for index, stage in enumerate(stages):
        if stage_is_done(manifest, stage, output):
            skipped.append(stage.value)
            continue

        outcome = runners[stage](output)
        for later in stages[index + 1 :]:
            manifest.stages.pop(later, None)
        manifest.stages[stage] = outcome.result

        waiting = outcome.result.status is StageStatus.WAITING_APPROVAL
        next_stage = stages[index + 1] if index + 1 < len(stages) else None
        manifest.resumable = waiting or next_stage is not None
        manifest.resume_from = stage if waiting else next_stage
        write_manifest(manifest_path, manifest)

        if outcome.result.status is StageStatus.FAILED:
            return {
                "ok": False,
                "failed_stage": stage.value,
                "error": outcome.result.error,
                "waiting_approval": False,
                "skipped_stages": skipped,
            }
        if waiting:
            return {
                "ok": False,
                "failed_stage": None,
                "error": None,
                "waiting_approval": True,
                "skipped_stages": skipped,
            }

    return {"ok": True, "failed_stage": None, "error": None, "waiting_approval": False,
            "skipped_stages": skipped}
