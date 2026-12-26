"""EDL + subtitles + audio -> vertical master, using only FFmpeg 5.1-era filters.

The core image ships Debian bookworm FFmpeg 5.1.9, so this module deliberately
avoids anything newer: `color`, `concat`, `subtitles` (libass), `aformat`,
`aresample`, `loudnorm`, `apad` and `atrim` all exist in 5.1.

Video is built from the EDL itself: colour blocks, still images and video
clips (scaled and cropped to 1080x1920 @ 30) of their declared lengths, with
the burned subtitle track carrying the words. Anything the renderer cannot
honestly draw raises instead of guessing.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from itertools import chain

from pydantic import Field

from engine.contracts import EDL, ElementDecision, ElementKind, StrictModel, SubtitleCue

DEFAULT_FPS = 30
DEFAULT_RESOLUTION = (1080, 1920)
ASS_FONT = "Noto Sans"
_ASS_HEADER_LINES = (
    "[Script Info]",
    "ScriptType: v4.00+",
    "PlayResX: {width}",
    "PlayResY: {height}",
    "WrapStyle: 2",
    "ScaledBorderAndShadow: yes",
    "",
    "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
    "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    "Style: Default,{font},64,&H00FFFFFF,&H000000FF,&H80000000,&H80000000,0,0,0,0,100,100,0,0,"
    "1,3,1,2,60,60,180,1",
    "",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
)


class MediaError(RuntimeError):
    """Raised when a media tool is missing or an FFmpeg job fails."""


class RenderResult(StrictModel):
    output_path: str
    duration_seconds: float = Field(gt=0)
    elements: int = Field(ge=1)
    cues: int = Field(ge=0)
    subtitle_path: str


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise MediaError(
            f"Missing binary: {name}. Install ffmpeg or run inside the core image "
            "(docker run --rm cine-core doctor --strict)."
        )
    return path


def run_media_command(command: Sequence[str], *, cwd: pathlib.Path | None = None) -> str:
    """Run a media tool, returning stderr; any failure names the tool and the last lines."""
    try:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise MediaError(f"Missing binary: {command[0]}") from exc
    if completed.returncode != 0:
        tail = " | ".join(completed.stderr.strip().splitlines()[-6:])
        raise MediaError(f"{command[0]} exited {completed.returncode}: {tail}")
    return completed.stderr


def ass_timestamp(seconds: float) -> str:
    if seconds < 0:
        raise MediaError(f"Subtitle timestamps cannot be negative: {seconds}")
    centiseconds = int(round(seconds * 100))
    hours, rest = divmod(centiseconds, 360_000)
    minutes, rest = divmod(rest, 6_000)
    whole, hundredths = divmod(rest, 100)
    return f"{hours}:{minutes:02d}:{whole:02d}.{hundredths:02d}"


def _ass_text(text: str) -> str:
    if any(character in text for character in "{}\\"):
        raise MediaError(
            "Subtitle text cannot contain braces or backslashes; ASS would read them as overrides"
        )
    if "\n" in text:
        return text.replace("\n", "\\N")
    return text


def build_ass(cues: Sequence[SubtitleCue], *, width: int, height: int) -> str:
    """Render cues as an ASS document with deterministic styling."""
    if not cues:
        raise MediaError("At least one subtitle cue is required to burn a subtitle track")
    ordered = sorted(cues, key=lambda cue: (cue.start_seconds, cue.index))
    previous_end = 0.0
    lines = [
        line.format(width=width, height=height, font=ASS_FONT) for line in _ASS_HEADER_LINES
    ]
    for cue in ordered:
        if cue.start_seconds < previous_end - 0.001:
            raise MediaError(f"Subtitle cue {cue.index} overlaps the previous cue")
        previous_end = cue.end_seconds
        start = ass_timestamp(cue.start_seconds)
        end = ass_timestamp(cue.end_seconds)
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{_ass_text(cue.text)}")
    return "\n".join(lines) + "\n"


def _element_seconds(element: ElementDecision) -> tuple[float, float]:
    if element.start_seconds is None or element.duration_seconds is None:
        raise MediaError(
            f"Element {element.name!r} needs start_seconds and duration_seconds before rendering"
        )
    return element.start_seconds, element.duration_seconds


_RENDERABLE = (ElementKind.COLOR, ElementKind.IMAGE, ElementKind.VIDEO)


def _require_renderable(element: ElementDecision) -> None:
    if element.kind not in _RENDERABLE:
        raise MediaError(
            f"Element {element.name!r} has kind {element.kind.value!r}; the renderer draws colour "
            "blocks, images and video clips, plus burned subtitles"
        )


def _media_path(element: ElementDecision) -> pathlib.Path:
    raw = element.parameters.get("path")
    if not isinstance(raw, str) or not raw.strip():
        raise MediaError(f"Element {element.name!r} needs parameters.path to an existing media file")
    path = pathlib.Path(raw)
    if not path.is_absolute():
        path = pathlib.Path.cwd() / path
    if not path.is_file():
        raise MediaError(f"Element {element.name!r} points at a missing file: {path}")
    return path


def _fit_chain(element: ElementDecision, *, width: int, height: int) -> str:
    fit = str(element.parameters.get("fit", "cover"))
    if fit == "cover":
        return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    if fit == "contain":
        background = str(element.parameters.get("background", "#0B1F33")).lstrip("#")
        if len(background) != 6:
            raise MediaError(
                f"Element {element.name!r} needs parameters.background as 6-digit hex, "
                f"got {background!r}"
            )
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x{background}"
        )
    raise MediaError(f"Element {element.name!r} has fit={fit!r}; use 'cover' or 'contain'")


def _trim_start(element: ElementDecision) -> float:
    raw = element.parameters.get("trim_start", 0.0)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise MediaError(
            f"Element {element.name!r} has a non-numeric trim_start: {raw!r}"
        ) from exc
    if value < 0:
        raise MediaError(f"Element {element.name!r} has a negative trim_start: {value}")
    return value


def _color_filter(element: ElementDecision, *, width: int, height: int, fps: int, label: str) -> str:
    color = str(element.parameters.get("color", "")).lstrip("#")
    if len(color) != 6:
        raise MediaError(
            f"Element {element.name!r} needs parameters.color as a 6-digit hex value, got {color!r}"
        )
    _, duration = _element_seconds(element)
    return (
        f"color=c=0x{color}:s={width}x{height}:r={fps}:d={duration:.3f},"
        f"format=yuv420p[{label}]"
    )


def _build_timeline(
    edl: EDL, *, width: int, height: int, fps: int
) -> tuple[list[list[str]], list[str], list[str]]:
    """Turn the EDL into FFmpeg input groups plus the chains that yield [vN] labels."""
    file_inputs: list[list[str]] = []
    filters: list[str] = []
    labels: list[str] = []
    expected_start = 0.0
    for index, element in enumerate(edl.elements):
        _require_renderable(element)
        start, duration = _element_seconds(element)
        if abs(start - expected_start) > 0.001:
            raise MediaError(
                f"Element {element.name!r} starts at {start:.3f}s but the previous element ends at "
                f"{expected_start:.3f}s; the renderer builds a gapless timeline"
            )
        expected_start = start + duration
        label = f"v{index}"

        if element.kind is ElementKind.COLOR:
            filters.append(_color_filter(element, width=width, height=height, fps=fps, label=label))
        elif element.kind is ElementKind.IMAGE:
            path = _media_path(element)
            file_inputs.append(
                [
                    "-loop",
                    "1",
                    "-framerate",
                    str(fps),
                    "-t",
                    f"{duration:.3f}",
                    "-i",
                    str(path),
                ]
            )
            filters.append(
                f"[{len(file_inputs) - 1}:v]"
                f"{_fit_chain(element, width=width, height=height)},"
                f"fps={fps},setsar=1,format=yuv420p[{label}]"
            )
        else:
            path = _media_path(element)
            file_inputs.append(
                [
                    "-ss",
                    f"{_trim_start(element):.3f}",
                    "-t",
                    f"{duration:.3f}",
                    "-i",
                    str(path),
                ]
            )
            filters.append(
                f"[{len(file_inputs) - 1}:v]"
                f"{_fit_chain(element, width=width, height=height)},"
                f"fps={fps},setsar=1,tpad=stop_mode=clone:stop_duration={duration:.3f},"
                f"trim=duration={duration:.3f},setpts=PTS-STARTPTS,format=yuv420p[{label}]"
            )
        labels.append(f"[{label}]")
    return file_inputs, filters, labels


def render_edl(
    edl: EDL,
    cues: Sequence[SubtitleCue],
    audio_path: str | pathlib.Path,
    output_path: str | pathlib.Path,
    *,
    preset: str = "veryfast",
    fps: int = DEFAULT_FPS,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    ffmpeg: str | None = None,
) -> RenderResult:
    """Render one vertical master: EDL media to 1080x1920@30, burned cues, normalised audio."""
    binary = ffmpeg or require_binary("ffmpeg")
    audio = pathlib.Path(audio_path)
    if not audio.is_file():
        raise MediaError(f"Audio input is missing: {audio}")
    output = pathlib.Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    width, height = resolution
    file_inputs, filters, labels = _build_timeline(edl, width=width, height=height, fps=fps)
    total = max(start + duration for start, duration in map(_element_seconds, edl.elements))
    if edl.total_duration_seconds is not None and edl.total_duration_seconds < total - 0.001:
        raise MediaError(
            f"EDL total_duration_seconds={edl.total_duration_seconds} is shorter than its elements "
            f"({total:.2f}s)"
        )

    with tempfile.TemporaryDirectory(prefix="cine-render-") as work:
        workdir = pathlib.Path(work)
        (workdir / "subs.ass").write_text(
            build_ass(cues, width=width, height=height), encoding="utf-8"
        )

        audio_index = len(file_inputs)
        filters.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[vcat]")
        filters.append("[vcat]subtitles=subs.ass[vout]")
        filters.append(
            f"[{audio_index}:a]aformat=channel_layouts=stereo,aresample=48000,"
            "loudnorm=I=-14:TP=-1:LRA=11,aresample=48000,"
            f"apad,atrim=0:{total:.3f}[aout]"
        )

        command = [
            binary,
            "-hide_banner",
            "-nostdin",
            "-y",
            *chain.from_iterable(file_inputs),
            "-i",
            str(audio.resolve()),
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "20",
            # Telegram bots upload at most 50 MB; this keeps a 90 s master near 42 MB.
            "-maxrate",
            "3500k",
            "-bufsize",
            "7000k",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-t",
            f"{total:.3f}",
            str(output.resolve()),
        ]
        run_media_command(command, cwd=workdir)
        subtitle_target = output.with_suffix(".ass")
        subtitle_target.write_text(
            (workdir / "subs.ass").read_text(encoding="utf-8"), encoding="utf-8"
        )

    if not output.is_file() or output.stat().st_size == 0:
        raise MediaError(f"FFmpeg reported success but produced no video at {output}")

    return RenderResult(
        output_path=str(output),
        duration_seconds=round(total, 3),
        elements=len(edl.elements),
        cues=len(cues),
        subtitle_path=str(subtitle_target),
    )
