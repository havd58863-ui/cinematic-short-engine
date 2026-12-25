import pathlib
from collections.abc import Callable

import pytest

from engine.contracts import EDL, AccountId, ElementDecision, SubtitleCue
from engine.edit.render import MediaError, ass_timestamp, build_ass, render_edl
from engine.qa.gates import probe_media, run_quality_gates
from engine.vertical_slice import SliceRequest, demo_direction


def test_ass_timestamp_is_centisecond_precise() -> None:
    assert ass_timestamp(0) == "0:00:00.00"
    assert ass_timestamp(2.5) == "0:00:02.50"
    assert ass_timestamp(61.25) == "0:01:01.25"
    assert ass_timestamp(3661.25) == "1:01:01.25"


def test_build_ass_orders_cues_and_declares_the_canvas() -> None:
    cues = [
        SubtitleCue(index=1, start_seconds=2.0, end_seconds=3.0, text="Second line"),
        SubtitleCue(index=0, start_seconds=1.0, end_seconds=2.0, text="First line"),
    ]
    document = build_ass(cues, width=1080, height=1920)
    assert "PlayResX: 1080" in document
    assert "PlayResY: 1920" in document
    assert document.count("Dialogue:") == 2
    assert document.index("First line") < document.index("Second line")


def test_build_ass_refuses_overlaps_and_override_braces() -> None:
    overlapping = [
        SubtitleCue(index=0, start_seconds=0.0, end_seconds=2.0, text="One"),
        SubtitleCue(index=1, start_seconds=1.5, end_seconds=3.0, text="Two"),
    ]
    with pytest.raises(MediaError, match="overlaps"):
        build_ass(overlapping, width=1080, height=1920)

    with pytest.raises(MediaError, match="braces or backslashes"):
        build_ass(
            [SubtitleCue(index=0, start_seconds=0.0, end_seconds=1.0, text="{\\an8}Centred")],
            width=1080,
            height=1920,
        )


def test_demo_direction_covers_the_whole_duration() -> None:
    request = SliceRequest(output_dir=pathlib.Path("/tmp/never-written"), duration_seconds=6.0)
    edl, storyboard, cues = demo_direction(request)
    assert len(edl.elements) == len(storyboard.shots) == len(cues) == 3
    covered = sum(element.duration_seconds or 0 for element in edl.elements)
    assert covered == pytest.approx(6.0, abs=0.01)
    assert all(cue.end_seconds <= 6.0 for cue in cues)


def test_render_refuses_elements_it_cannot_draw(tmp_path: pathlib.Path) -> None:
    edl = EDL(
        account=AccountId.PSYCHOLOGY,
        elements=[
            ElementDecision(
                kind="sfx",
                name="riser",
                why="Builds pressure under the reveal without adding words.",
                narrative_function="tension",
                start_seconds=0.0,
                duration_seconds=1.0,
            )
        ],
        total_duration_seconds=1.0,
    )
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"")
    with pytest.raises(MediaError, match="only draws colour blocks"):
        render_edl(edl, [], audio, tmp_path / "out.mp4")


def test_render_produces_a_master_that_passes_the_gates(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    request = SliceRequest(output_dir=tmp_path, duration_seconds=5.0)
    edl, _, cues = demo_direction(request)
    audio = make_tone(tmp_path / "voice.wav", 5.0)

    result = render_edl(edl, cues, audio, tmp_path / "final.mp4", preset="ultrafast")

    assert pathlib.Path(result.output_path).is_file()
    assert pathlib.Path(result.subtitle_path).is_file()
    probe = probe_media(result.output_path)
    assert (probe.width, probe.height) == (1080, 1920)
    assert probe.fps == pytest.approx(30.0, abs=0.01)
    assert probe.audio_channels == 2
    assert probe.audio_sample_rate == 48000
    assert probe.duration_seconds == pytest.approx(5.0, abs=0.1)

    report = run_quality_gates(result.output_path, expected_duration=5.0)
    assert report.ok, report.failures
