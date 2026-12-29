"""Audio mastering: measured loudnorm to the house target in quality_gates.yaml.

Two passes: measure the source with `loudnorm=print_format=json`, then apply
linear normalisation with those measurements. A silent source has no measurable
loudness, so it falls back to dynamic mode instead of inventing numbers.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
from typing import Any

from pydantic import Field

from engine.config import load_quality_gates_config
from engine.contracts import StrictModel
from engine.edit.render import MediaError, require_binary, run_media_command
from engine.qa.gates import measure_loudness

_LOUDNESS_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}")
_SILENCE_LUFS = -70.0
TAIL_PAD_SECONDS = 0.6
CLOSING_FADE_SECONDS = 0.15


class MasteringResult(StrictModel):
    path: str
    source: str
    mode: str = Field(pattern="^(linear|dynamic)$")
    lufs_before: float
    lufs_after: float
    true_peak_dbtp: float
    # The natural tail the master keeps so the last word is never clipped away.
    duration_seconds: float = Field(default=0.0, ge=0)
    tail_pad_seconds: float = Field(default=0.0, ge=0)
    fade_out_seconds: float = Field(default=0.0, ge=0)


def source_seconds(path: pathlib.Path, ffprobe: str) -> float:
    """The narration's real length; the jump to the pad and the fade are computed from it."""
    completed = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise MediaError(f"ffprobe could not read the length of {path}")
    return float(completed.stdout.strip())


def _measure_source(path: pathlib.Path, ffmpeg: str) -> dict[str, Any]:
    stderr = run_media_command(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "loudnorm=print_format=json",
            "-f",
            "null",
            "-",
        ]
    )
    matches = _LOUDNESS_RE.findall(stderr)
    if not matches:
        raise MediaError(f"Could not measure loudness of {path}")
    return json.loads(matches[-1])


def master_audio(
    source: str | pathlib.Path,
    target: str | pathlib.Path | None = None,
    *,
    config_dir: str | pathlib.Path | None = None,
    target_lufs: float | None = None,
    true_peak_dbtp: float | None = None,
    ffmpeg: str | None = None,
    tail_pad_seconds: float = TAIL_PAD_SECONDS,
    fade_out_seconds: float = CLOSING_FADE_SECONDS,
) -> MasteringResult:
    """Normalise the narration and keep a natural tail, never a cut on the last word."""
    binary = ffmpeg or require_binary("ffmpeg")
    technical = load_quality_gates_config(config_dir)["technical"]
    lufs = technical["loudness_target_lufs"] if target_lufs is None else target_lufs
    peak = technical["true_peak_dbtp_max"] if true_peak_dbtp is None else true_peak_dbtp

    src = pathlib.Path(source)
    if not src.is_file():
        raise MediaError(f"Cannot master a missing file: {src}")
    out = pathlib.Path(target) if target else src.with_name(f"{src.stem}_mastered.wav")

    measured = _measure_source(src, binary)
    measured_i = float(measured["input_i"])
    if math.isfinite(measured_i) and measured_i > _SILENCE_LUFS:
        chain = (
            f"loudnorm=linear=true:I={lufs}:TP={peak}:LRA=11:"
            f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
            f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
            f"offset={measured['target_offset']},aresample=48000"
        )
        mode = "linear"
    else:
        chain = f"loudnorm=I={lufs}:TP={peak}:LRA=11,aresample=48000"
        mode = "dynamic"

    # The pad and the fade exist so the final word is spoken, then released. The fade
    # sits entirely inside the pad, so no spoken sample is attenuated.
    spoken = source_seconds(src, require_binary("ffprobe"))
    pad = max(tail_pad_seconds, 0.0)
    fade = min(max(fade_out_seconds, 0.0), pad) if pad else 0.0
    tail = ""
    if pad:
        tail = f",apad=pad_dur={pad:.3f}"
        if fade:
            fade_start = round(spoken + pad - fade, 3)
            tail += f",afade=t=out:st={max(fade_start, 0.0):.3f}:d={fade:.3f}"

    run_media_command(
        [
            binary,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(src),
            "-af",
            f"aformat=channel_layouts=stereo,{chain}{tail}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out),
        ]
    )
    if not out.is_file() or out.stat().st_size == 0:
        raise MediaError(f"Mastering produced no audio at {out}")
    after = measure_loudness(out)
    return MasteringResult(
        path=str(out),
        source=str(src),
        mode=mode,
        lufs_before=round(measured_i, 2) if math.isfinite(measured_i) else -99.0,
        lufs_after=after.integrated_lufs,
        true_peak_dbtp=after.true_peak_dbtp,
        duration_seconds=round(spoken + pad, 3),
        tail_pad_seconds=pad,
        fade_out_seconds=fade,
    )
