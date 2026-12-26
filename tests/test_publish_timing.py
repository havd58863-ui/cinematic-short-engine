"""Publish runs follow the narration; scripts drive prompts and headlines."""

from __future__ import annotations

import json
import pathlib

import pytest

from engine.contracts import AccountId
from engine.orchestrator import PipelineRequest, run_pipeline
from engine.orchestrator.timing import publish_cut

FIELDS = ["hook", "curiosity", "final_line"]
SCRIPT = {
    "hook": "one two three four five six seven eight nine",
    "curiosity": " ".join(["word"] * 150),
    "final_line": " ".join(["end"] * 15),
    "visual_prompts": [{"beat": "hook", "visual_prompt": "A dark half open door"}],
    "on_screen_text": ["no answer yet"],
}


@pytest.mark.parametrize("total", [70.0, 81.3, 90.0])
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


def test_an_offline_publish_run_delivers_a_long_video(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "run"
    result = run_pipeline(
        PipelineRequest(
            account=AccountId.PSYCHOLOGY, output_dir=out, run_id="publish-test", preset="ultrafast"
        )
    )
    assert result["ok"] is True, result.get("error")
    delivery = json.loads((out / "delivery.json").read_text())
    assert 70 <= delivery["duration_seconds"] <= 90
