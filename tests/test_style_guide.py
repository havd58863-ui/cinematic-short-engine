"""Each account owns exactly one art-direction guide, and neither wears the other's look."""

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
    StyleIsolationError,
    apply_style,
    assert_style_isolated,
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
GUIDES = ((PSYCH, "poetic_stillness"), (STORY, "lantern_anime"))


def _guide(account: AccountId) -> dict:
    guide = load_style_guide(account.value)
    assert guide is not None, account.value
    return guide


@pytest.mark.parametrize(("account", "guide_id"), GUIDES)
def test_each_account_owns_one_guide(account: AccountId, guide_id: str) -> None:
    guide = _guide(account)

    assert guide["account"] == account.value
    assert guide["id"] == guide_id
    assert guide["lighting"] and guide["palette"]["base"] and guide["camera"]["allowed_moves"]
    assert guide["lenses"] and guide["textures"] and guide["forbidden"]
    assert guide["isolation_markers"]
    low, high = guide["rhythm"]["visual_change_seconds"]
    assert 0 < low <= high


def test_the_two_guides_share_no_identity_word() -> None:
    psych = _guide(PSYCH)
    story = _guide(STORY)

    assert not set(psych["isolation_markers"]) & set(story["isolation_markers"])
    psych_prefix = style_prefix(PSYCH).lower()
    story_prefix = style_prefix(STORY).lower()
    for word in ("muted sage", "warm ivory", "mineral blue", "honey-gold"):
        assert word not in story_prefix
    for word in ("lantern amber", "wool cream", "barn red", "spruce green", "night slate"):
        assert word not in psych_prefix
    assert psych_prefix.startswith("poetic stillness")
    assert story_prefix.startswith("lantern anime")


@pytest.mark.parametrize(
    ("account", "title"), ((PSYCH, "POETIC STILLNESS"), (STORY, "LANTERN ANIME"))
)
def test_the_document_sits_beside_its_structured_rules(account: AccountId, title: str) -> None:
    guide = _guide(account)

    document = pathlib.Path(guide["path"]).parent / guide["source_document"]
    assert document.is_file()
    assert title in document.read_text(encoding="utf-8")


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


def test_validate_configuration_reads_one_guide_per_account() -> None:
    result = validate_configuration()

    assert result["style_guides"] == {
        "account_01_psychology": "poetic_stillness",
        "account_02_storytelling": "lantern_anime",
    }


@pytest.mark.parametrize("account", (PSYCH, STORY))
def test_direction_prompts_carry_their_own_guide(account: AccountId) -> None:
    shots, _ = publish_cut(SCRIPT, FIELDS, 70.0, account=account)

    prefix = style_prefix(account)
    assert shots
    for shot in shots:
        assert prefix[:60] in shot.prompt
        assert len(shot.prompt) <= 1900
    assert shots[0].prompt.startswith("A dark half open door")
    for shot in shots:
        assert f"The {shot.beat.replace('_', ' ')} beat says:" in shot.prompt


def test_no_prompt_wears_the_other_accounts_look() -> None:
    psych_shots, _ = publish_cut(SCRIPT, FIELDS, 70.0, account=PSYCH)
    story_shots, _ = publish_cut(SCRIPT, FIELDS, 70.0, account=STORY)

    story_markers = _guide(STORY)["isolation_markers"]
    psych_markers = _guide(PSYCH)["isolation_markers"]
    for shot in psych_shots:
        lowered = shot.prompt.lower()
        assert not any(marker in lowered for marker in story_markers)
    for shot in story_shots:
        lowered = shot.prompt.lower()
        assert not any(marker in lowered for marker in psych_markers)


@pytest.mark.parametrize("account", (PSYCH, STORY))
def test_applying_the_guide_twice_changes_nothing(account: AccountId) -> None:
    once = apply_style("A door opens on a quiet room.", account)
    twice = apply_style(once, account)

    assert twice == once
    assert style_prefix(account)[:40] in once


def test_a_prompt_may_not_wear_the_other_accounts_look() -> None:
    with pytest.raises(StyleIsolationError, match="account_01_psychology visual identity"):
        assert_style_isolated("A poetic stillness frame with mineral blue light", STORY)

    with pytest.raises(StyleIsolationError, match="account_02_storytelling visual identity"):
        assert_style_isolated("Lantern anime frames in lantern amber and barn red", PSYCH)

    # One shared material or colour word is a coincidence; the storefront does not abort a shot.
    assert_style_isolated("A kitchen lit by brass evening light", STORY)
    assert_style_isolated("A doorway in stone plaster", PSYCH)
    # The guide's own opening sentence can only arrive by injection.
    with pytest.raises(StyleIsolationError, match="account_01_psychology visual identity"):
        assert_style_isolated(style_prefix(PSYCH)[:70], STORY)
    with pytest.raises(StyleIsolationError, match="account_02_storytelling visual identity"):
        assert_style_isolated(style_prefix(STORY)[:70], PSYCH)


@pytest.mark.parametrize("account", (PSYCH, STORY))
def test_reference_prompts_follow_the_same_rule(account: AccountId) -> None:
    other = STORY if account is PSYCH else PSYCH

    def storyboard(value: AccountId) -> Storyboard:
        return Storyboard(
            account=value,
            shots=[
                StoryboardShot(
                    index=0,
                    name="shot_01",
                    prompt="A quiet doorway in early light.",
                    duration_seconds=4,
                )
            ],
        )

    own = storyboard(account)
    foreign = storyboard(other)

    assert style_prefix(account)[:40] in character_prompt(own)
    assert style_prefix(account)[:40] in reference_requests(own, output_dir="runs/x")[1].prompt
    assert style_prefix(account)[:40] not in character_prompt(foreign)
    for request in reference_requests(foreign, output_dir="runs/x"):
        assert request.prompt.startswith(("Recurring protagonist", "Scene reference"))


@pytest.mark.parametrize("account", (PSYCH, STORY))
def test_the_shot_seam_styles_what_the_model_receives(
    account: AccountId, tmp_path: pathlib.Path
) -> None:
    request = ShotRequest(
        account=account,
        shot_id="shot_01",
        prompt='The curiosity beat says: "why the waiting feels safe".',
        duration_seconds=1.0,
        output_path=tmp_path / "shot.mp4",
    )

    assert style_prefix(account)[:40] in _styled_prompt(request)
    assert _styled_prompt(request) != request.prompt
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
