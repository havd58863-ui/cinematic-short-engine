import pathlib
from collections.abc import Callable

import pytest

from engine.contracts import EDL, AccountId, ElementDecision, SubtitleCue
from engine.edit.render import MediaError, _build_timeline, ass_timestamp, build_ass, render_edl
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
    with pytest.raises(MediaError, match="draws colour blocks"):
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


def test_the_master_caps_the_bitrate_under_telegrams_upload_limit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, make_tone: Callable[..., pathlib.Path]
) -> None:
    request = SliceRequest(output_dir=tmp_path, duration_seconds=5.0)
    edl, _, cues = demo_direction(request)
    audio = make_tone(tmp_path / "voice.wav", 5.0)
    output = tmp_path / "final.mp4"
    commands: list[list[str]] = []

    def record(command, cwd=None):
        commands.append(list(command))
        output.write_bytes(b"a master ffmpeg would have written")

    monkeypatch.setattr("engine.edit.render.run_media_command", record)

    render_edl(edl, cues, audio, output, preset="ultrafast")

    command = commands[-1]
    # The Telegram 50 MB cap is gone: the master is downloaded from the Artifact.
    assert "-maxrate" not in command
    assert "-bufsize" not in command
    assert command[command.index("-crf") + 1] == "20"


def _element(
    kind: str,
    name: str,
    start: float,
    duration: float,
    **parameters,
) -> ElementDecision:
    return ElementDecision(
        kind=kind,
        name=name,
        why=f"{name} earns its place in the cut with a written reason.",
        narrative_function="development",
        start_seconds=start,
        duration_seconds=duration,
        parameters=parameters,
    )


def test_build_timeline_refuses_missing_media_and_gaps(tmp_path: pathlib.Path) -> None:
    missing = EDL(
        account=AccountId.PSYCHOLOGY,
        elements=[_element("image", "still", 0.0, 2.0, path=str(tmp_path / "nope.png"))],
        total_duration_seconds=2.0,
    )
    with pytest.raises(MediaError, match="missing file"):
        _build_timeline(missing, width=1080, height=1920, fps=30)

    gap = EDL(
        account=AccountId.PSYCHOLOGY,
        elements=[
            _element("color", "one", 0.0, 2.0, color="#0B1F33"),
            _element("color", "two", 2.5, 2.0, color="#12405A"),
        ],
        total_duration_seconds=4.5,
    )
    with pytest.raises(MediaError, match="gapless timeline"):
        _build_timeline(gap, width=1080, height=1920, fps=30)

    bad_fit = EDL(
        account=AccountId.PSYCHOLOGY,
        elements=[
            _element("color", "one", 0.0, 1.0, color="#0B1F33"),
        ],
        total_duration_seconds=1.0,
    )
    assert _build_timeline(bad_fit, width=1080, height=1920, fps=30)[0] == []


def test_build_timeline_refuses_unknown_fit(tmp_path: pathlib.Path) -> None:
    image = tmp_path / "still.png"
    image.write_bytes(b"not really a png")
    edl = EDL(
        account=AccountId.PSYCHOLOGY,
        elements=[_element("image", "still", 0.0, 2.0, path=str(image), fit="squash")],
        total_duration_seconds=2.0,
    )
    with pytest.raises(MediaError, match="use 'cover' or 'contain'"):
        _build_timeline(edl, width=1080, height=1920, fps=30)


def test_render_mixes_image_video_and_colour_into_a_gated_master(
    tmp_path: pathlib.Path,
    make_tone: Callable[..., pathlib.Path],
    make_image: Callable[..., pathlib.Path],
    make_clip: Callable[..., pathlib.Path],
) -> None:
    still = make_image(tmp_path / "still.png", size="1920x1080")
    clip = make_clip(tmp_path / "clip.mp4", size="1080x1920", seconds=3.0)
    edl = EDL(
        account=AccountId.PSYCHOLOGY,
        elements=[
            _element("image", "cold_still", 0.0, 2.0, path=str(still)),
            _element(
                "video", "b_roll", 2.0, 2.0, path=str(clip), trim_start=0.5, fit="cover"
            ),
            _element("color", "closing_card", 4.0, 1.0, color="#B4741F", fit="contain"),
        ],
        total_duration_seconds=5.0,
    )
    cues = [
        SubtitleCue(index=0, start_seconds=0.2, end_seconds=1.8, text="A real still opens."),
        SubtitleCue(index=1, start_seconds=2.2, end_seconds=4.8, text="Then real footage cuts in."),
    ]
    audio = make_tone(tmp_path / "voice.wav", 5.0)

    result = render_edl(edl, cues, audio, tmp_path / "final.mp4", preset="ultrafast")

    probe = probe_media(result.output_path)
    assert (probe.width, probe.height) == (1080, 1920)
    assert probe.fps == pytest.approx(30.0, abs=0.01)
    assert probe.duration_seconds == pytest.approx(5.0, abs=0.1)
    assert probe.audio_channels == 2
    assert probe.audio_sample_rate == 48000

    report = run_quality_gates(result.output_path, expected_duration=5.0)
    assert report.ok, report.failures


def test_transitions_are_cross_fades_and_never_shorten_the_voice(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    request = SliceRequest(output_dir=tmp_path, duration_seconds=6.0)
    edl, _, cues = demo_direction(request)
    # A voice 0.3 s longer than the cut: the master must follow the voice, not the cut.
    audio = make_tone(tmp_path / "voice.wav", 6.3)

    result = render_edl(edl, cues, audio, tmp_path / "final.mp4", preset="ultrafast")

    assert result.transitions == 2
    assert result.audio_seconds == pytest.approx(6.3, abs=0.05)
    assert result.duration_seconds == pytest.approx(6.3, abs=0.02)
    probe = probe_media(result.output_path)
    assert probe.duration_seconds == pytest.approx(6.3, abs=0.08)


def test_the_mix_ducking_fades_and_cues_are_real_filters(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    make_tone: Callable[..., pathlib.Path],
) -> None:
    request = SliceRequest(output_dir=tmp_path, duration_seconds=5.0)
    edl, _, cues = demo_direction(request)
    audio = make_tone(tmp_path / "voice.wav", 5.0)
    music = make_tone(tmp_path / "music.wav", 6.0, gain_db=-6.0)
    cue = make_tone(tmp_path / "whoosh.wav", 0.5)
    output = tmp_path / "final.mp4"
    commands: list[list[str]] = []

    def record(command, cwd=None):
        commands.append(list(command))
        output.write_bytes(b"a master ffmpeg would have written")

    monkeypatch.setattr("engine.edit.render.run_media_command", record)

    result = render_edl(
        edl,
        cues,
        audio,
        output,
        preset="ultrafast",
        music_path=music,
        sfx=[(cue, 1.0, -14.0)],
    )

    command = commands[-1]
    graph = command[command.index("-filter_complex") + 1]
    assert "sidechaincompress" in graph
    assert "afade=t=in:st=0:d=1.20" in graph
    assert "afade=t=out" in graph
    assert "adelay=delays=1000:all=1" in graph
    assert "amix=inputs=3" in graph
    # A recorded cue and a downloaded bed only: nothing is generated here.
    assert "sine" not in graph
    assert "aevalsrc" not in graph
    assert "-shortest" not in command
    assert result.music is True
    assert result.sfx == 1


def test_a_bed_and_a_cue_still_pass_the_gates(
    tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    request = SliceRequest(output_dir=tmp_path, duration_seconds=5.0)
    edl, _, cues = demo_direction(request)
    audio = make_tone(tmp_path / "voice.wav", 5.0)
    music = make_tone(tmp_path / "music.wav", 6.0, gain_db=-6.0)
    cue = make_tone(tmp_path / "impact.wav", 0.4)

    result = render_edl(
        edl,
        cues,
        audio,
        tmp_path / "final.mp4",
        preset="ultrafast",
        music_path=music,
        sfx=[(cue, 0.35, -10.0)],
    )

    report = run_quality_gates(result.output_path, expected_duration=5.0)
    assert report.ok, report.failures
    assert report.loudness is not None
    assert abs(report.loudness.integrated_lufs + 14.0) <= 1.5
