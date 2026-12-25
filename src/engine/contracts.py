"""Typed inter-stage contracts.

Every creative element that can enter a video must carry a written reason.
The ElementDecision model enforces that rule before editing or generation, and
the timeline/manifest models below make ordering, provenance and resumability
explicit instead of implicit in workflow code.
"""

from __future__ import annotations

import json
import pathlib
from datetime import datetime
from enum import StrEnum
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AccountId(StrEnum):
    PSYCHOLOGY = "account_01_psychology"
    STORYTELLING = "account_02_storytelling"


class StageName(StrEnum):
    ACCOUNT_LOCK = "00_account_lock"
    SIGNAL_GATHER = "01_signal_gather"
    IDEA_ANALYSIS = "02_idea_analysis"
    IDEA_SELECTION = "03_idea_selection"
    SCRIPT = "04_script"
    DIRECTION = "05_direction"
    VOICE = "06_voice"
    GENERATION = "07_generation"
    EDIT = "08_edit"
    QUALITY = "09_quality"
    APPROVAL = "10_approval"
    DELIVERY = "11_delivery"


class StageStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_APPROVAL = "waiting_approval"


class ElementKind(StrEnum):
    SHOT = "shot"
    CAMERA_MOVE = "camera_move"
    TRANSITION = "transition"
    SFX = "sfx"
    MUSIC_CUE = "music_cue"
    SILENCE = "silence"
    TEXT = "text"
    COLOR = "color"
    IMAGE = "image"
    VIDEO = "video"


class RunRequest(StrictModel):
    account: AccountId
    requested_by: str = Field(min_length=1, max_length=120)
    brief: str | None = Field(default=None, max_length=4000)
    dry_run: bool = False


class ElementDecision(StrictModel):
    kind: ElementKind
    name: str = Field(min_length=1, max_length=120)
    why: str = Field(min_length=12, max_length=1000)
    narrative_function: str = Field(min_length=3, max_length=300)
    start_seconds: float | None = Field(default=None, ge=0)
    duration_seconds: float | None = Field(default=None, gt=0)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("why")
    @classmethod
    def why_must_explain(cls, value: str) -> str:
        words = value.split()
        if len(words) < 3:
            raise ValueError("why must be a real explanation of at least three words")
        return value


class StageResult(StrictModel):
    stage: StageName
    status: StageStatus
    artifacts: list[str] = Field(default_factory=list)
    metrics: dict[str, float | int | str | bool] = Field(default_factory=dict)
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def failed_stage_must_name_the_error(self) -> StageResult:
        if self.status is StageStatus.FAILED and not self.error:
            raise ValueError("A failed stage must carry a named error; silent downgrade is forbidden")
        if self.status is StageStatus.COMPLETED and self.error:
            raise ValueError("A completed stage cannot also carry an error")
        return self


class ApprovalDecision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"


class EDL(StrictModel):
    """Edit decision list: ordered timeline of justified elements."""

    account: AccountId
    elements: list[ElementDecision] = Field(min_length=1)
    total_duration_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def timeline_is_ordered_and_bounded(self) -> EDL:
        for element in self.elements:
            anchored = element.start_seconds is not None
            if anchored != (element.duration_seconds is not None):
                raise ValueError(
                    f"element {element.name!r} must carry both start_seconds and duration_seconds"
                )
        starts = [e.start_seconds for e in self.elements if e.start_seconds is not None]
        if any(later < earlier for earlier, later in zip(starts, starts[1:], strict=False)):
            raise ValueError("EDL elements must be ordered by start_seconds")
        if self.total_duration_seconds is not None:
            last_end = max(
                (e.start_seconds or 0) + (e.duration_seconds or 0) for e in self.elements
            )
            if last_end > self.total_duration_seconds + 0.001:
                raise ValueError("an EDL element ends after total_duration_seconds")
        return self


class StoryboardShot(StrictModel):
    index: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=8, max_length=2000)
    duration_seconds: float = Field(gt=0, le=30)
    camera_move: str | None = Field(default=None, max_length=120)
    transition_in: str | None = Field(default=None, max_length=120)


class Storyboard(StrictModel):
    account: AccountId
    shots: list[StoryboardShot] = Field(min_length=1)
    continuity_notes: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def shots_are_indexed_in_order(self) -> Storyboard:
        indices = [shot.index for shot in self.shots]
        if indices != list(range(len(indices))):
            raise ValueError("storyboard shots must be indexed 0..n-1 in sequence order")
        return self


class SubtitleCue(StrictModel):
    index: int = Field(ge=0)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    text: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def cue_ends_after_it_starts(self) -> SubtitleCue:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("a subtitle cue must end after it starts")
        return self


class Provenance(StrictModel):
    code_version: str = Field(min_length=1, max_length=120)
    config_versions: dict[str, int] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    seed: int = Field(ge=0)
    started_at: datetime
    host: str = Field(min_length=1, max_length=120)


class RunManifest(StrictModel):
    run_id: str = Field(min_length=4, max_length=120)
    account: AccountId
    created_at: datetime
    stages: dict[StageName, StageResult] = Field(default_factory=dict)
    provenance: Provenance
    resumable: bool = False
    resume_from: StageName | None = None

    @model_validator(mode="after")
    def stages_and_resume_state_agree(self) -> RunManifest:
        for stage, result in self.stages.items():
            if result.stage != stage:
                raise ValueError(
                    f"stages[{stage.value}] carries a result for {result.stage.value}"
                )
        if self.resumable and self.resume_from is None:
            raise ValueError("a resumable run must name the stage to resume from")
        if not self.resumable and self.resume_from is not None:
            raise ValueError("a non-resumable run cannot name a resume stage")
        return self


class ApprovalEvent(StrictModel):
    run_id: str = Field(min_length=4, max_length=120)
    stage: StageName
    approver: str = Field(min_length=1, max_length=120)
    decision: ApprovalDecision
    decided_at: datetime
    note: str | None = Field(default=None, max_length=1000)
    artifact_refs: list[str] = Field(default_factory=list)
    # Older logs predate the field; the delivery gate refuses an event whose account
    # is known and different, and a run without one keeps its legacy behaviour.
    account: AccountId | None = None

    @model_validator(mode="after")
    def rejection_carries_a_reason(self) -> ApprovalEvent:
        words = (self.note or "").split()
        if self.decision is ApprovalDecision.REJECTED and len(words) < 3:
            raise ValueError("a rejection must carry a written reason of at least three words")
        return self


CONTRACT_MODELS: tuple[type[BaseModel], ...] = (
    RunRequest,
    ElementDecision,
    StageResult,
    EDL,
    Storyboard,
    StoryboardShot,
    SubtitleCue,
    Provenance,
    RunManifest,
    ApprovalEvent,
)


def json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return a contract's JSON Schema after jsonschema has verified it is valid."""
    schema = model.model_json_schema()
    Draft202012Validator.check_schema(schema)
    return schema


def export_json_schemas(target_dir: str | pathlib.Path) -> list[pathlib.Path]:
    """Write one verified JSON Schema per contract; return the written paths."""
    directory = pathlib.Path(target_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[pathlib.Path] = []
    for model in CONTRACT_MODELS:
        path = directory / f"{model.__name__}.schema.json"
        path.write_text(
            json.dumps(json_schema(model), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written
