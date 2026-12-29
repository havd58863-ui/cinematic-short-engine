"""The brief belongs to the account: no run may write from the other account's idea."""

from __future__ import annotations

import json
import pathlib
import shutil
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from engine.config import ConfigError, load_default_brief, validate_configuration
from engine.contracts import AccountId
from engine.orchestrator import PipelineRequest, run_pipeline
from engine.orchestrator.pipeline import REQUEST_NAME, resolve_brief
from engine.validation import detect_cross_account_leaks

PSYCH = AccountId.PSYCHOLOGY
STORY = AccountId.STORYTELLING


def test_the_request_no_longer_carries_a_hardcoded_brief(tmp_path: pathlib.Path) -> None:
    request = PipelineRequest(account=STORY, output_dir=tmp_path / "run")

    assert request.brief is None
    assert resolve_brief(request) == load_default_brief(STORY)


def test_each_account_has_its_own_default_brief() -> None:
    psych = load_default_brief(PSYCH)
    story = load_default_brief(STORY)

    assert psych != story
    assert len(psych.split()) >= 6 and len(story.split()) >= 6
    # A default brief may not import the other account's vocabulary.
    assert detect_cross_account_leaks(psych, PSYCH) == []
    assert detect_cross_account_leaks(story, STORY) == []


def test_validate_configuration_publishes_both_default_briefs() -> None:
    result = validate_configuration()

    assert set(result["default_briefs"]) == {PSYCH.value, STORY.value}
    assert result["default_briefs"][STORY.value] == load_default_brief(STORY)


def test_a_default_brief_with_the_other_accounts_words_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    config = tmp_path / "config"
    shutil.copytree(pathlib.Path("config"), config)
    account = config / "accounts" / "account_02_storytelling.yaml"
    text = account.read_text(encoding="utf-8")
    account.write_text(
        text.replace(
            "A library book is returned exactly every ten years",
            "A psychological mechanism is returned exactly every ten years",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="another account's vocabulary"):
        validate_configuration(config)


def test_an_explicit_brief_wins_over_the_account_default(tmp_path: pathlib.Path) -> None:
    request = PipelineRequest(
        account=PSYCH, output_dir=tmp_path / "run", brief="A lighthouse keeps its own hours."
    )

    assert resolve_brief(request) == "A lighthouse keeps its own hours."


def test_a_blank_explicit_brief_falls_back_instead_of_leaking(
    tmp_path: pathlib.Path,
) -> None:
    # The model refuses a sub-8-character brief outright; the resolver also treats a
    # blank string as "no brief", so a cleared text field can never silence the stage.
    with pytest.raises(ValidationError):
        PipelineRequest(account=STORY, output_dir=tmp_path / "run", brief="   ")

    blank = SimpleNamespace(account=STORY, brief="   ")
    assert resolve_brief(blank) == load_default_brief(STORY)


def test_the_run_echo_records_the_resolved_brief(tmp_path: pathlib.Path) -> None:
    output = tmp_path / "run"
    result = run_pipeline(
        PipelineRequest(
            account=STORY,
            output_dir=output,
            run_id="brief-test",
            duration_seconds=5.0,
            preset="ultrafast",
        )
    )

    assert result["ok"] is True, result.get("error")
    echo = json.loads((output / REQUEST_NAME).read_text(encoding="utf-8"))
    assert echo["brief"] == load_default_brief(STORY)
    assert echo["brief_source"] == "account_default"
