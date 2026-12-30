"""The voice says the script's spoken words and nothing else, on both accounts.

Each case drives the real path: the dirty script goes through `spoken_text` and the
resulting `VoiceRequest` is posted by `GeminiTTSProvider`, so the assertion is made on
the payload that would actually leave the machine.
"""

from __future__ import annotations

import base64
import pathlib

import pytest

from engine.audio.providers import GeminiTTSProvider, VoiceRequest
from engine.brain.spoken import SpokenTextError, clean_spoken, spoken_text
from engine.brain.transport import TransportError
from engine.config import load_voices_config
from engine.contracts import AccountId
from engine.orchestrator.pipeline import _spoken_text

PSYCH = AccountId.PSYCHOLOGY
STORY = AccountId.STORYTELLING
AUDIO_BYTES = b"RIFF-fake-wav-for-the-payload-test"

# Labels, markdown, stage directions and non-spoken fields, exactly as a drifting
# writer returns them. Only the plain sentences may be spoken.
DIRTY = {
    PSYCH: {
        "hook": "**hook:** Attention *narrows* [cut to black] under uncertainty.",
        "curiosity": "You do not decide to wait; (whisper) the waiting decides for you.",
        "psychological_mechanism": "## The loop\n`Certainty` costs more than movement.",
        "realization": "The pause was the decision.",
        "final_line": "- It always was.",
        "title": "The Waiting Room",
        "hook_family": "second-person admission",
        "visual_metaphor": "a corridor that folds into itself",
        "on_screen_text": ["ATTENTION NARROWS", "THE PAUSE WAS THE DECISION"],
        "visual_prompts": [{"beat": "hook", "visual_prompt": "empty corridor at 3am"}],
        "self_scores": {"hook": 9},
        "edits": ["tightened the open"],
    },
    STORY: {
        "cold_open": "cold_open: The lamp was still on [fade in] when I came back.",
        "question": "Who leaves a light on (deliberately) for nine years?",
        "journey": "Every winter she wrote the same **letter** and burned `<sigh>` it.",
        "discovery": "The drawer held forty-one envelopes.",
        "emotional_turn": "I had been reading my own name.",
        "payoff": "She kept the light for the walk home.",
        "after_image": "It is still on.",
        "title": "Nine Winters",
        "world": "a village that forgets its dead slowly",
        "hero_shot": "the lamp in the window at dusk",
        "on_screen_text": ["STILL ON"],
        "visual_prompts": [{"beat": "cold_open", "visual_prompt": "lamp in a dark window"}],
        "self_scores": {"cold_open": 8},
        "edits": ["removed a metaphor"],
    },
}

SPOKEN = {
    PSYCH: (
        "Attention narrows under uncertainty. "
        "You do not decide to wait; the waiting decides for you. "
        "The loop Certainty costs more than movement. "
        "The pause was the decision. "
        "It always was."
    ),
    STORY: (
        "The lamp was still on when I came back. "
        "Who leaves a light on for nine years? "
        "Every winter she wrote the same letter and burned it. "
        "The drawer held forty-one envelopes. "
        "I had been reading my own name. "
        "She kept the light for the walk home. "
        "It is still on."
    ),
}

FORBIDDEN = (
    "**",
    "[",
    "]",
    "(",
    ")",
    "<",
    ">",
    "`",
    "#",
    "hook:",
    "cold_open:",
    "on_screen_text",
    "visual_prompt",
    "ATTENTION NARROWS",
    "STILL ON",
    "corridor",
    "lamp in a dark window",
    "whisper",
    "sigh",
    "cut to black",
    "fade in",
)


def _profile(account: AccountId) -> dict:
    return dict(load_voices_config()["accounts"][account.value])


def _reply() -> dict:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/wav",
                                "data": base64.b64encode(AUDIO_BYTES).decode(),
                            }
                        }
                    ]
                }
            }
        ]
    }


def _narration(payload: dict) -> str:
    return payload["contents"][0]["parts"][0]["text"]


@pytest.mark.parametrize("account", [PSYCH, STORY])
def test_the_narration_is_the_spoken_fields_and_nothing_else(account: AccountId) -> None:
    narration = spoken_text(DIRTY[account], account)

    assert narration == SPOKEN[account]
    for token in FORBIDDEN:
        assert token not in narration


@pytest.mark.parametrize("account", [PSYCH, STORY])
def test_the_pipeline_voice_text_matches_the_spoken_words(account: AccountId) -> None:
    assert _spoken_text(DIRTY[account], account) == SPOKEN[account]


@pytest.mark.parametrize("account", [PSYCH, STORY])
def test_the_gemini_payload_speaks_the_narration_alone(
    account: AccountId, stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([_reply()])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "env-only-key"}
    )
    profile = _profile(account)
    request = VoiceRequest(
        account=account,
        text=_spoken_text(DIRTY[account], account),
        output_path=tmp_path / "voice.wav",
    )

    provider.synthesize(request, profile)

    payload = stub.calls[0]["payload"]
    part = payload["contents"][0]["parts"][0]
    assert _narration(payload) == SPOKEN[account]
    assert part["text"] == SPOKEN[account]
    # 3.8 TTS rejects developer instructions: the style travels as part metadata.
    assert part["speech_metadata"] == {"style": profile["style"]}
    assert "systemInstruction" not in payload
    assert profile["style"] not in _narration(payload)
    for token in FORBIDDEN:
        assert token not in _narration(payload)


def test_a_missing_spoken_field_invents_nothing() -> None:
    assert clean_spoken(None) == ""
    assert spoken_text({"hook": "Only this line is spoken."}, PSYCH) == "Only this line is spoken."


def test_a_script_with_no_spoken_words_is_refused() -> None:
    with pytest.raises(SpokenTextError, match="no spoken words"):
        spoken_text({"title": "A title only", "on_screen_text": ["HEADLINE"]}, PSYCH)


def test_a_link_keeps_its_words_and_loses_its_url() -> None:
    assert clean_spoken("See [the study](https://example.test/x) now.") == "See the study now."


def test_a_model_that_refuses_the_developer_instruction_still_speaks_the_text(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    refused = TransportError(
        "HTTP 400: Developer instruction is not enabled for this model", status=400
    )
    stub = stub_transport([refused, _reply()])
    provider = GeminiTTSProvider(
        load_voices_config(), transport=stub, environ={"GEMINI_API_KEY": "env-only-key"}
    )
    profile = _profile(PSYCH)
    request = VoiceRequest(
        account=PSYCH, text="You wait for certainty.", output_path=tmp_path / "voice.wav"
    )

    result = provider.synthesize(request, profile)

    second = stub.calls[1]["payload"]
    assert _narration(second) == "You wait for certainty."
    assert "systemInstruction" not in second
    assert "speech_metadata" not in second["contents"][0]["parts"][0]
    assert result.fallback_reason and "style field" in result.fallback_reason
