"""Publish runs follow the narration; scripts drive prompts and headlines."""

from __future__ import annotations

import json
import pathlib

import pytest

from engine.audio.mastering import TAIL_PAD_SECONDS
from engine.audio.providers import StubTTSProvider, SynthesisResult, VoiceRequest
from engine.contracts import AccountId
from engine.edit.render import MediaError
from engine.orchestrator import PipelineRequest, run_pipeline
from engine.orchestrator.timing import audio_seconds, publish_cut, publish_seconds

FIELDS = ["hook", "curiosity", "final_line"]
SCRIPT = {
    "hook": "one two three four five six seven eight nine",
    "curiosity": " ".join(["word"] * 150),
    "final_line": " ".join(["end"] * 15),
    "visual_prompts": [{"beat": "hook", "visual_prompt": "A dark half open door"}],
    "on_screen_text": ["no answer yet"],
}


@pytest.mark.parametrize("total", [70.0, 81.3, 90.0, 101.6])
def test_the_cut_covers_the_narration_without_gaps(total: float) -> None:
    shots, captions = publish_cut(SCRIPT, FIELDS, total)
    end = 0.0
    for shot in shots:
        assert shot.start == pytest.approx(end, abs=0.002)
        assert 0 < shot.duration <= 8.05
        end = shot.start + shot.duration
    assert end == pytest.approx(total, abs=0.02)
    assert shots[0].prompt.startswith("A dark half open door")
    assert captions[0].text.startswith("NO ANSWER YET\n")
    assert all(a.end <= b.start + 0.001 for a, b in zip(captions, captions[1:], strict=False))


@pytest.mark.parametrize("seconds", [30.5, 101.6, 124.5])
def test_a_publish_narration_is_used_at_its_real_length(
    make_tone, tmp_path: pathlib.Path, seconds: float
) -> None:
    path = make_tone(tmp_path / "voice.wav", seconds, silent=True)

    assert publish_seconds(path) == pytest.approx(seconds, abs=0.05)
    assert not list(tmp_path.glob("*_fitted.wav"))


@pytest.mark.parametrize("seconds", [29.9, 125.4])
def test_a_narration_no_script_could_produce_is_refused(
    make_tone, tmp_path: pathlib.Path, seconds: float
) -> None:
    path = make_tone(tmp_path / "voice.wav", seconds, silent=True)

    with pytest.raises(MediaError, match="outside the 30-125s"):
        publish_seconds(path)


class LongNarrationVoice:
    """Speaks a fixed length whatever the plan asked for: live #20 came back at 101.6 s."""

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._stub = StubTTSProvider()

    def synthesize(self, request: VoiceRequest, *, model: str | None = None) -> SynthesisResult:
        paced = request.model_copy(update={"seconds": self._seconds})
        return self._stub.synthesize(paced, model=model)


def test_a_101_6_second_narration_publishes_without_retiming(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "run"
    result = run_pipeline(
        PipelineRequest(
            account=AccountId.STORYTELLING,
            output_dir=out,
            run_id="live-20-replay",
            preset="ultrafast",
        ),
        voice=LongNarrationVoice(101.6),
    )

    assert result["ok"] is True, result.get("error")
    mastered = audio_seconds(out / "voice_mastered.wav")
    assert mastered == pytest.approx(101.6 + TAIL_PAD_SECONDS, abs=0.2)
    edl = json.loads((out / "edl.json").read_text())
    assert edl["total_duration_seconds"] == pytest.approx(mastered, abs=0.05)
    storyboard = json.loads((out / "storyboard.json").read_text())
    shots = storyboard["shots"]
    assert sum(shot["duration_seconds"] for shot in shots) == pytest.approx(mastered, abs=0.02)
    assert len(shots) > 90 / 8  # the cut grew with the voice instead of being squeezed
    delivery = json.loads((out / "delivery.json").read_text())
    assert delivery["duration_seconds"] == pytest.approx(mastered, abs=0.05)
    assert not list(out.glob("*_fitted.wav"))


def test_an_offline_publish_run_delivers_a_long_video(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "run"
    result = run_pipeline(
        PipelineRequest(
            account=AccountId.PSYCHOLOGY, output_dir=out, run_id="publish-test", preset="ultrafast"
        )
    )
    assert result["ok"] is True, result.get("error")
    delivery = json.loads((out / "delivery.json").read_text())
    assert 60 <= delivery["duration_seconds"] <= 120
