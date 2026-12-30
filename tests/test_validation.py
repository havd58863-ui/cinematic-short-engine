"""Negative/positive unit cases for engine.validation (owner spec section 19)."""

import pytest

from engine.config import ConfigError
from engine.contracts import AccountId
from engine.validation import (
    BeatBudget,
    FailureCode,
    ScriptConstraints,
    ValidationStatus,
    detect_cross_account_leaks,
    load_account_leaks,
    load_script_constraints,
    validate_script,
)

SPOKEN = ["hook", "curiosity", "psychological_mechanism", "realization", "final_line"]

# Production thresholds come from config/writing_gate.yaml, never from this file.
PSYCH = load_script_constraints(AccountId.PSYCHOLOGY)
STORY = load_script_constraints(AccountId.STORYTELLING)


def filler(tag: str, count: int) -> str:
    return " ".join(f"{tag}{i}" for i in range(count)) + "."


def valid_psych() -> dict:
    return {
        "account": PSYCH.account.value,
        "title": "The Weight of Quiet",
        "hook_family": "recognition",
        "visual_metaphor": "A phone glowing face-up in an empty room.",
        "hook": filler("h", 10),
        "curiosity": filler("c", 40),
        "psychological_mechanism": filler("m", 70),
        "realization": filler("r", 55),
        "final_line": filler("f", 15),
    }


def valid_story() -> dict:
    return {
        "account": STORY.account.value,
        "title": "The Lamp That Waited",
        "world": "A northern town under low grey light.",
        "hero_shot": "A lone figure at a rain-bright window.",
        "cold_open": filler("co", 12),
        "question": filler("qu", 12),
        "journey": filler("jo", 55),
        "discovery": filler("di", 30),
        "emotional_turn": filler("et", 25),
        "payoff": filler("pa", 23),
        "after_image": filler("ai", 12),
    }


def codes(report) -> set[FailureCode]:
    return {issue.code for issue in report.issues}


def test_valid_script_passes():
    report = validate_script(valid_psych(), PSYCH)
    assert report.status is ValidationStatus.PASSED
    assert report.issues == []
    assert report.metrics["spoken_words"] == 190


def test_a_story_two_beats_a_few_words_short_still_passes():
    report = validate_script(valid_story(), STORY)
    assert report.status is ValidationStatus.PASSED, report.issues
    assert report.metrics["words_emotional_turn"] == 25
    assert report.metrics["words_payoff"] == 23


def test_a_story_beat_below_the_relaxed_floor_still_fails():
    obj = valid_story()
    obj["payoff"] = filler("pa", 15)
    report = validate_script(obj, STORY)
    assert FailureCode.BEAT_BELOW_MIN in codes(report)
    assert next(i for i in report.issues if i.code is FailureCode.BEAT_BELOW_MIN).field == "payoff"


def test_beat_too_short_names_field_and_deficit():
    obj = valid_psych()
    obj["psychological_mechanism"] = filler("m", 30)
    report = validate_script(obj, PSYCH)
    assert FailureCode.BEAT_BELOW_MIN in codes(report)
    issue = next(i for i in report.issues if i.code is FailureCode.BEAT_BELOW_MIN)
    assert issue.field == "psychological_mechanism"
    deficit = PSYCH.beat_budgets["psychological_mechanism"].min_words - 30
    assert f"by at least {deficit} words" in issue.repair_hint  # exact deficit, not 'make it longer'


def test_hook_over_three_seconds_rejected():
    obj = valid_psych()
    obj["hook"] = filler("h", 13)
    report = validate_script(obj, PSYCH)
    assert FailureCode.HOOK_TOO_LONG in codes(report)


def test_unsupported_research_claim_rejected():
    obj = valid_psych()
    obj["psychological_mechanism"] = filler("m", 65) + " Research shows this always happens."
    report = validate_script(obj, PSYCH)
    assert FailureCode.UNSUPPORTED_CLAIM in codes(report)


def test_camera_direction_inside_narration_rejected():
    obj = valid_psych()
    obj["curiosity"] = filler("c", 33) + " The camera pans out slowly here."
    report = validate_script(obj, PSYCH)
    assert FailureCode.STAGE_DIRECTION_IN_NARRATION in codes(report)


def test_banned_cta_rejected():
    obj = valid_psych()
    obj["final_line"] = filler("f", 12)[:-1] + " like and subscribe."
    report = validate_script(obj, PSYCH)
    assert FailureCode.BANNED_PHRASE in codes(report)


def test_empty_required_beat_rejected():
    obj = valid_psych()
    obj["curiosity"] = "   "
    report = validate_script(obj, PSYCH)
    assert FailureCode.EMPTY_FIELD in codes(report)


def test_repeated_sentences_rejected():
    obj = valid_psych()
    obj["psychological_mechanism"] = " ".join(["Silence grows heavier each night without answers."] * 9)
    report = validate_script(obj, PSYCH)
    assert FailureCode.REPETITION in codes(report)


def test_non_english_narration_rejected():
    obj = valid_psych()
    arabic = "هذا النص عربي بالكامل ولا ينتمي إلى السكريبت الإنجليزي أبدا في هذا الحساب"
    obj["curiosity"] = " ".join([arabic] * 3) + "."
    report = validate_script(obj, PSYCH)
    assert FailureCode.LANGUAGE_MISMATCH in codes(report)


def test_duplicated_function_fields_rejected():
    spec = ScriptConstraints(
        account=AccountId.STORYTELLING,
        spoken_fields=["journey"],
        required_fields=["journey", "after_image", "hero_shot"],
        total_words=(10, 300),
        beat_budgets={"journey": BeatBudget(min_words=5, max_words=200)},
        must_differ=[("after_image", "hero_shot")],
    )
    same = "A single lantern flickers in the distance, lighting the way through the snow."
    obj = {"journey": filler("j", 40), "after_image": same, "hero_shot": same}
    report = validate_script(obj, spec)
    assert FailureCode.FIELD_DUPLICATION in codes(report)


def test_total_above_max_rejected():
    spec = ScriptConstraints(
        account=AccountId.PSYCHOLOGY,
        spoken_fields=["journey"],
        required_fields=["journey"],
        total_words=(10, 50),
        beat_budgets={"journey": BeatBudget(min_words=5, max_words=200)},
    )
    report = validate_script({"journey": filler("j", 80)}, spec)
    assert FailureCode.WORDS_ABOVE_MAX in codes(report)


def test_missing_field_named():
    obj = valid_psych()
    del obj["title"]
    report = validate_script(obj, PSYCH)
    assert FailureCode.MISSING_FIELD in codes(report)


def test_empty_required_field_rejected():
    obj = valid_psych()
    obj["title"] = ""
    report = validate_script(obj, PSYCH)
    assert FailureCode.EMPTY_FIELD in codes(report)
    issue = next(i for i in report.issues if i.code is FailureCode.EMPTY_FIELD)
    assert issue.field == "title"


def test_whitespace_only_required_field_rejected():
    obj = valid_psych()
    obj["visual_metaphor"] = "   \t "
    report = validate_script(obj, PSYCH)
    assert FailureCode.EMPTY_FIELD in codes(report)
    assert next(i for i in report.issues if i.code is FailureCode.EMPTY_FIELD).field == "visual_metaphor"


def test_a_219_word_story_passes_validation_first_time():
    obj = valid_story()
    obj["question"] = filler("qu", 13)
    obj["journey"] = filler("jo", 70)
    obj["discovery"] = filler("di", 45)
    obj["emotional_turn"] = filler("et", 35)
    obj["payoff"] = filler("pa", 32)
    obj["after_image"] = filler("ai", 12)

    report = validate_script(obj, STORY)

    assert report.status is ValidationStatus.PASSED
    assert report.issues == []
    assert report.metrics["spoken_words"] == 219


def test_constraints_are_read_from_writing_gate():
    psych = load_script_constraints(AccountId.PSYCHOLOGY)
    story = load_script_constraints(AccountId.STORYTELLING)
    assert psych.total_words == (130, 250)
    assert psych.hard_total_words == (80, 290)
    assert psych.beat_budgets["hook"] == BeatBudget(min_words=5, max_words=12)
    assert psych.hook_field == "hook"
    assert psych.hook_max_words == 12
    assert psych.must_differ == [
        ("psychological_mechanism", "realization"),
        ("realization", "final_line"),
    ]
    assert psych.min_english_ratio == 0.95
    assert psych.max_repetition_ratio == 0.15
    assert psych.duplication_threshold == 0.85
    assert story.total_words == (130, 260)
    assert story.hard_total_words == (80, 290)
    assert story.beat_budgets["journey"] == BeatBudget(min_words=34, max_words=110)
    assert "hero_shot" in story.required_fields
    edit = load_script_constraints(AccountId.PSYCHOLOGY, task_type="edit")
    assert "edits" in edit.required_fields
    assert "title" not in edit.required_fields


def test_unknown_task_type_is_named():
    with pytest.raises(ConfigError):
        load_script_constraints(AccountId.PSYCHOLOGY, task_type="storyboard")


def test_non_object_fails_validation_outright():
    report = validate_script("not a script", PSYCH)
    assert report.status is ValidationStatus.FAILED
    assert report.issues[0].code is FailureCode.SCHEMA_INVALID


def test_editor_nested_script_validates():
    spec = PSYCH.model_copy(update={"required_fields": SPOKEN})
    script = {k: v for k, v in valid_psych().items() if k != "title"}
    obj = {"revised_script": script}
    report = validate_script(obj, spec, script_field="revised_script")
    assert report.status is ValidationStatus.PASSED


from engine.validation import validate_editor_extras  # noqa: E402


def test_editor_extras_require_justified_edits():
    ok = {"edits": [{"where": "hook", "change": "cut preamble", "why": "lands hook in time"}] * 4}
    assert validate_editor_extras(ok) == []
    few = validate_editor_extras({"edits": [{"where": "a", "change": "b", "why": "one two three four"}]})
    assert few[0].code is FailureCode.EDITS_TOO_FEW
    no_why = validate_editor_extras({"edits": [{"where": "a", "change": "b", "why": ""}] * 4})
    assert no_why and no_why[0].code is FailureCode.EDIT_WHY_MISSING


def test_declared_account_must_match_the_constraints():
    obj = valid_psych()
    obj["account"] = AccountId.STORYTELLING.value
    report = validate_script(obj, PSYCH)
    issue = next(i for i in report.issues if i.code is FailureCode.ACCOUNT_MISMATCH)
    assert issue.expected == AccountId.PSYCHOLOGY.value
    assert issue.actual == AccountId.STORYTELLING.value
    assert report.status is ValidationStatus.REPAIR_REQUIRED


def test_unknown_account_value_is_named():
    obj = valid_psych()
    obj["account"] = "account_03_unknown"
    report = validate_script(obj, PSYCH)
    issue = next(i for i in report.issues if i.code is FailureCode.ACCOUNT_MISMATCH)
    assert "account_03_unknown" in issue.actual


def test_matching_account_is_recorded_in_metrics():
    report = validate_script(valid_psych(), PSYCH)
    assert report.status is ValidationStatus.PASSED
    assert report.metrics["account"] == AccountId.PSYCHOLOGY.value
    assert report.metrics["declared_account"] == AccountId.PSYCHOLOGY.value


def test_forbidden_cross_account_term_is_flagged():
    obj = valid_psych()
    obj["final_line"] = filler("f", 15) + " Once upon a time."
    report = validate_script(
        obj, PSYCH, forbidden_terms=load_account_leaks(AccountId.PSYCHOLOGY)
    )
    issue = next(i for i in report.issues if i.code is FailureCode.CROSS_ACCOUNT_TERM)
    assert issue.actual == "found: 'once upon a time'"
    assert "storybook" in issue.repair_hint.lower() or "forbids" in issue.repair_hint
    assert report.metrics["cross_account_terms"] == 1


def test_cross_account_terms_are_ignored_when_not_supplied():
    obj = valid_psych()
    obj["final_line"] = filler("f", 15) + " Once upon a time."
    assert FailureCode.CROSS_ACCOUNT_TERM not in codes(validate_script(obj, PSYCH))


def test_detect_cross_account_leaks_matches_whole_phrases():
    assert [leak.term for leak in detect_cross_account_leaks(
        "It ends like a fairy tale.", AccountId.PSYCHOLOGY
    )] == ["fairy tale"]
    assert detect_cross_account_leaks("He shelved the storybooks.", AccountId.PSYCHOLOGY) == []
    assert detect_cross_account_leaks(
        "Attention narrows under uncertainty.", AccountId.PSYCHOLOGY
    ) == []
    assert [leak.term for leak in detect_cross_account_leaks(
        "The psychological mechanism explains why you wait.", AccountId.STORYTELLING
    )] == ["psychological mechanism", "explains why you"]
