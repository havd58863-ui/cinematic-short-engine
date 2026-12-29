"""One art-direction guide, bound to account 01, and provably absent from account 02."""

from __future__ import annotations

import pathlib
import shutil

import pytest

from engine.config import ConfigError, load_style_guide, validate_configuration
from engine.contracts import AccountId, Storyboard, StoryboardShot
from engine.orchestrator.timing import publish_cut
from engine.visuals.references import character_prompt, reference_requests
from engine.visuals.shots import ShotRequest, StubShotProvider, _styled_prompt
from engine.visuals.style import (
    STORYTELLING_MARKERS,
    StyleIsolationError,
    apply_style,
    assert_style_isolated,
    style_guide,
    style_prefix,
)

PSYCH = AccountId.PSYCHOLOGY
STORY = AccountId.STORYTELLING
SCRIPT = {
    "hook": "one two three four five six seven eight nine",
    "curiosity": " ".join(["word"] * 120),
    "final_line": " ".join(["end"] * 15),
    "visual_prompts": [{"beat": "hook", "visual_prompt": "A dark half open door"}],
    "on_screen_text": ["no answer yet"],
}
FIELDS = ["hook", "curiosity", "final_line"]


def test_the_guide_belongs_to_account_one_only() -> None:
    guide = load_style_guide(PSYCH.value)

    assert guide is not None
    assert guide["account"] == PSYCH.value
    assert guide["id"] == "poetic_stillness"
    assert guide["lighting"] and guide["palette"]["base"] and guide["camera"]["allowed_moves"]
    assert guide["lenses"] and guide["textures"] and guide["forbidden"]
    assert guide["rhythm"]["visual_change_seconds"] == [2.0, 4.0]
    assert guide["negative_prompt"].lower().startswith("generic motivational stock footage")
    # Account 02 has no guide at all: its prompts must stay exactly as they were.
    assert load_style_guide(STORY.value) is None
    assert style_prefix(STORY) == ""
    assert style_prefix(PSYCH).startswith("Poetic Stillness")


def test_the_document_sits_beside_its_structured_rules() -> None:
    guide = load_style_guide(PSYCH.value)
    assert guide is not None

    document = pathlib.Path(guide["path"]).parent / guide["source_document"]
    assert document.is_file()
    assert "POETIC STILLNESS" in document.read_text(encoding="utf-8")


def test_a_guide_declared_for_another_account_is_refused(tmp_path: pathlib.Path) -> None:
    config = tmp_path / "config"
    (config).mkdir()
    shutil.copytree(pathlib.Path("config/accounts"), config / "accounts")
    planted = config / "style_guide" / "account_02_storytelling"
    planted.mkdir(parents=True)
    (planted / "style.yaml").write_text(
        "schema_version: 1\naccount: account_01_psychology\n", encoding="utf-8"
    )

    with pytest.raises(ConfigError, match="belongs to exactly one account"):
        load_style_guide(STORY.value, config)


def test_validate_configuration_reads_the_guide_for_one_account() -> None:
    result = validate_configuration()

    assert result["style_guides"] == {
        "account_01_psychology": "poetic_stillness",
        "account_02_storytelling": None,
    }


def test_direction_prompts_carry_the_guide_for_account_one() -> None:
    shots, _ = publish_cut(SCRIPT, FIELDS, 70.0, account=PSYCH)

    prefix = style_prefix(PSYCH)
    assert shots
    for shot in shots:
        assert prefix[:60] in shot.prompt
        assert len(shot.prompt) <= 1900
    assert shots[0].prompt.startswith("A dark half open door")
    # Every shot names the paragraph it belongs to, references or not.
    for shot in shots:
        assert f"The {shot.beat.replace('_', ' ')} beat says:" in shot.prompt


def test_direction_prompts_for_account_two_carry_no_guide() -> None:
    guided = publish_cut(SCRIPT, FIELDS, 70.0, account=PSYCH)
    without = publish_cut(SCRIPT, FIELDS, 70.0, account=STORY)
    plain = publish_cut(SCRIPT, FIELDS, 70.0)

    assert [shot.prompt for shot in without[0]] == [shot.prompt for shot in plain[0]]
    assert [shot.prompt for shot in guided[0]] != [shot.prompt for shot in without[0]]
    for shot in without[0]:
        lowered = shot.prompt.lower()
        assert not any(marker in lowered for marker in style_guide(PSYCH)["isolation_markers"])
        assert not any(marker in lowered for marker in STORYTELLING_MARKERS)


def test_applying_the_guide_twice_changes_nothing() -> None:
    once = apply_style("A door opens on a quiet room.", PSYCH)
    twice = apply_style(once, PSYCH)

    assert twice == once
    assert style_prefix(PSYCH)[:40] in once


def test_a_storytelling_prompt_may_not_carry_the_psychology_look() -> None:
    with pytest.raises(StyleIsolationError, match="account_01_psychology visual identity"):
        assert_style_isolated("A poetic stillness frame with mineral blue light", STORY)

    with pytest.raises(StyleIsolationError, match="account_02_storytelling visual identity"):
        assert_style_isolated("Storybook realism in a warm nostalgic kitchen", PSYCH)

    # One shared colour word is a coincidence; the storefront does not abort a shot.
    assert_style_isolated("A kitchen lit by honey-gold evening light", STORY)
    assert_style_isolated("A doorway in warm ivory plaster", PSYCH)
    # The guide's own opening sentence can only arrive by injection.
    with pytest.raises(StyleIsolationError, match="account_01_psychology visual identity"):
        assert_style_isolated(style_prefix(PSYCH)[:70], STORY)


def test_reference_prompts_follow_the_same_rule() -> None:
    def storyboard(account: AccountId) -> Storyboard:
        return Storyboard(
            account=account,
            shots=[
                StoryboardShot(
                    index=0, name="shot_01", prompt="A quiet doorway in early light.", duration_seconds=4
                )
            ],
        )

    psych = storyboard(PSYCH)
    story = storyboard(STORY)

    assert style_prefix(PSYCH)[:40] in character_prompt(psych)
    assert style_prefix(PSYCH)[:40] in reference_requests(psych, output_dir="runs/x")[1].prompt
    assert style_prefix(STORY) == ""
    assert style_prefix(PSYCH)[:40] not in character_prompt(story)
    for request in reference_requests(story, output_dir="runs/x"):
        assert request.prompt.startswith(("Recurring protagonist", "Scene reference"))


def test_the_shot_seam_styles_what_the_model_receives(tmp_path: pathlib.Path) -> None:
    request = ShotRequest(
        account=PSYCH,
        shot_id="shot_01",
        prompt='The curiosity beat says: "why the waiting feels safe".',
        duration_seconds=1.0,
        output_path=tmp_path / "shot.mp4",
    )
    story_request = request.model_copy(update={"account": STORY})

    assert style_prefix(PSYCH)[:40] in _styled_prompt(request)
    assert _styled_prompt(story_request) == story_request.prompt
    # The provider still writes a real, checked clip through the same seam.
    result = StubShotProvider(preset="ultrafast").generate(request)
    assert result.check.ok, result.check.issues


def test_a_leaking_shot_prompt_is_refused_before_generation(tmp_path: pathlib.Path) -> None:
    provider = StubShotProvider(preset="ultrafast")
    request = ShotRequest(
        account=STORY,
        shot_id="shot_01",
        prompt="A poetic stillness frame with warm ivory and muted sage light.",
        duration_seconds=1.0,
        output_path=tmp_path / "shot.mp4",
    )

    with pytest.raises(StyleIsolationError):
        provider.generate(request)
    assert not request.output_path.exists()
