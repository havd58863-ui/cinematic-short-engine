import json
from datetime import UTC, datetime

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from engine.contracts import (
    EDL,
    AccountId,
    ApprovalEvent,
    ElementDecision,
    Provenance,
    RunManifest,
    RunRequest,
    StageName,
    StageResult,
    StageStatus,
    Storyboard,
    StoryboardShot,
    SubtitleCue,
    export_json_schemas,
    json_schema,
)


def test_run_request_requires_a_valid_account() -> None:
    request = RunRequest(account=AccountId.PSYCHOLOGY, requested_by="owner")
    assert request.account is AccountId.PSYCHOLOGY
    with pytest.raises(ValidationError):
        RunRequest(account="unknown", requested_by="owner")


def test_every_element_must_justify_itself() -> None:
    valid = ElementDecision(
        kind="transition",
        name="soft dissolve",
        why="Moves from uncertainty into the mechanism without breaking the dreamlike mood.",
        narrative_function="bridge hook to mechanism",
    )
    assert valid.kind.value == "transition"

    with pytest.raises(ValidationError):
        ElementDecision(
            kind="transition",
            name="random spin",
            why="looks cool",
            narrative_function="decoration",
        )


def test_failed_stage_cannot_hide_its_error() -> None:
    with pytest.raises(ValidationError):
        StageResult(stage=StageName.GENERATION, status=StageStatus.FAILED)

    named = StageResult(
        stage=StageName.GENERATION,
        status=StageStatus.FAILED,
        error="Reactor smoke returned no video track",
    )
    assert named.error


def _element(name: str, start: float | None, duration: float | None) -> ElementDecision:
    return ElementDecision(
        kind="shot",
        name=name,
        why="Carries the realisation beat without repeating the mechanism line.",
        narrative_function="beat",
        start_seconds=start,
        duration_seconds=duration,
    )


def _provenance() -> Provenance:
    return Provenance(
        code_version="269a0c6",
        config_versions={"writing_gate": 1, "quality_gates": 1},
        models={"writer": "gemma4:12b@sha256:6114515d"},
        seed=7,
        started_at=datetime(2026, 12, 24, 21, 0, tzinfo=UTC),
        host="ubuntu-24.04-runner",
    )


def test_edl_keeps_elements_ordered_and_bounded() -> None:
    edl = EDL(
        account=AccountId.PSYCHOLOGY,
        elements=[_element("open", 0.0, 4.0), _element("turn", 4.0, 6.0)],
        total_duration_seconds=10.0,
    )
    assert [element.name for element in edl.elements] == ["open", "turn"]

    with pytest.raises(ValidationError, match="ordered by start_seconds"):
        EDL(
            account=AccountId.PSYCHOLOGY,
            elements=[_element("late", 8.0, 2.0), _element("early", 1.0, 2.0)],
        )

    with pytest.raises(ValidationError, match="both start_seconds and duration_seconds"):
        EDL(account=AccountId.PSYCHOLOGY, elements=[_element("half-timed", 2.0, None)])

    with pytest.raises(ValidationError, match="ends after total_duration_seconds"):
        EDL(
            account=AccountId.PSYCHOLOGY,
            elements=[_element("long", 8.0, 5.0)],
            total_duration_seconds=10.0,
        )


def test_storyboard_shots_must_be_indexed_in_sequence() -> None:
    shot = {"name": "kitchen", "prompt": "A quiet kitchen at dusk, warm practical light",
            "duration_seconds": 6.0}
    storyboard = Storyboard(
        account=AccountId.STORYTELLING,
        shots=[StoryboardShot(index=0, **shot), StoryboardShot(index=1, **shot)],
    )
    assert len(storyboard.shots) == 2

    with pytest.raises(ValidationError, match="indexed 0..n-1"):
        Storyboard(account=AccountId.STORYTELLING, shots=[StoryboardShot(index=1, **shot)])


def test_subtitle_cue_cannot_end_before_it_starts() -> None:
    assert SubtitleCue(index=0, start_seconds=0.5, end_seconds=2.0, text="Real line").text
    with pytest.raises(ValidationError, match="end after it starts"):
        SubtitleCue(index=0, start_seconds=3.0, end_seconds=3.0, text="Zero length")


def test_run_manifest_binds_stages_and_resume_state() -> None:
    manifest = RunManifest(
        run_id="run-0001",
        account=AccountId.PSYCHOLOGY,
        created_at=datetime(2026, 12, 24, 21, 5, tzinfo=UTC),
        stages={StageName.SCRIPT: StageResult(stage=StageName.SCRIPT, status=StageStatus.COMPLETED)},
        provenance=_provenance(),
    )
    assert manifest.resumable is False

    with pytest.raises(ValidationError, match="carries a result for"):
        RunManifest(
            run_id="run-0002",
            account=AccountId.PSYCHOLOGY,
            created_at=datetime(2026, 12, 24, 21, 5, tzinfo=UTC),
            stages={StageName.SCRIPT: StageResult(stage=StageName.EDIT, status=StageStatus.COMPLETED)},
            provenance=_provenance(),
        )

    with pytest.raises(ValidationError, match="must name the stage to resume from"):
        RunManifest(
            run_id="run-0003",
            account=AccountId.PSYCHOLOGY,
            created_at=datetime(2026, 12, 24, 21, 5, tzinfo=UTC),
            provenance=_provenance(),
            resumable=True,
        )

    with pytest.raises(ValidationError, match="cannot name a resume stage"):
        RunManifest(
            run_id="run-0004",
            account=AccountId.PSYCHOLOGY,
            created_at=datetime(2026, 12, 24, 21, 5, tzinfo=UTC),
            provenance=_provenance(),
            resume_from=StageName.VOICE,
        )

    resumable = RunManifest(
        run_id="run-0005",
        account=AccountId.PSYCHOLOGY,
        created_at=datetime(2026, 12, 24, 21, 5, tzinfo=UTC),
        provenance=_provenance(),
        resumable=True,
        resume_from=StageName.VOICE,
    )
    assert resumable.resume_from is StageName.VOICE


def test_rejection_needs_a_written_reason() -> None:
    approved = ApprovalEvent(
        run_id="run-0001",
        stage=StageName.SCRIPT,
        approver="owner",
        decision="approved",
        decided_at=datetime(2026, 12, 24, 21, 30, tzinfo=UTC),
    )
    assert approved.decision.value == "approved"

    with pytest.raises(ValidationError, match="at least three words"):
        ApprovalEvent(
            run_id="run-0001",
            stage=StageName.SCRIPT,
            approver="owner",
            decision="rejected",
            decided_at=datetime(2026, 12, 24, 21, 30, tzinfo=UTC),
            note="no",
        )

    rejected = ApprovalEvent(
        run_id="run-0001",
        stage=StageName.SCRIPT,
        approver="owner",
        decision="rejected",
        decided_at=datetime(2026, 12, 24, 21, 30, tzinfo=UTC),
        note="Hook repeats the mechanism line",
    )
    assert rejected.note


def test_schemas_export_and_validate(tmp_path) -> None:
    paths = export_json_schemas(tmp_path)
    names = {path.name for path in paths}
    assert {"EDL.schema.json", "Storyboard.schema.json", "RunManifest.schema.json",
            "ApprovalEvent.schema.json", "SubtitleCue.schema.json"} <= names

    schema = json_schema(EDL)
    Draft202012Validator.check_schema(schema)
    assert "elements" in schema["properties"]
    assert "why" in json_schema(ElementDecision)["properties"]
    assert json.loads((tmp_path / "SubtitleCue.schema.json").read_text())["title"] == "SubtitleCue"
