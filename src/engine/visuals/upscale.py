"""HD upscale: lift a shot to the 1080x1920 master only when it falls short.

Two adapters behind one interface:

* `RealEsrganUpscaler` — Real-ESRGAN on a GPU, driven per frame directory, then
  re-encoded at 30 fps. Point `REALESRGAN_BIN` at the ncnn-vulkan binary
  (`realesrgan-ncnn-vulkan`) or at the Kaggle GPU wrapper around
  `inference_realesrgan.py`; `REALESRGAN_ARGS` carries its arguments with `{in}`
  and `{out}` placeholders.
* `FfmpegUpscaler` — one Lanczos rescale and crop: the light local fallback.

Neither touches a shot that already meets the master size, so a shot is never
upscaled twice and never softened for nothing.
"""

from __future__ import annotations

import os
import pathlib
import shlex
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import Field

from engine.contracts import StrictModel
from engine.edit.render import MediaError, run_media_command
from engine.qa.gates import probe_media

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_FPS = 30
REALESRGAN_BIN_ENV = "REALESRGAN_BIN"
REALESRGAN_ARGS_ENV = "REALESRGAN_ARGS"
DEFAULT_REALESRGAN_ARGS = "-i {in} -o {out} -s 4 -n realesrgan-x4plus"


class UpscaleError(RuntimeError):
    """The requested upscaler cannot run, or it produced nothing usable."""


class UpscaleResult(StrictModel):
    path: str
    method: str = Field(pattern="^(none|ffmpeg|realesrgan)$")
    upscaled: bool
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Upscaler(Protocol):
    name: str

    def upscale(
        self, shot: str | pathlib.Path, *, target: tuple[int, int] = (TARGET_WIDTH, TARGET_HEIGHT)
    ) -> UpscaleResult: ...


def needs_upscale(width: int, height: int, target: tuple[int, int]) -> bool:
    return width < target[0] or height < target[1]


def _fit_filter(target: tuple[int, int]) -> str:
    width, height = target
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={TARGET_FPS}"
    )


def _reencode(source: pathlib.Path, output: pathlib.Path, *, target: tuple[int, int]) -> None:
    run_media_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-vf",
            _fit_filter(target),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ]
    )


def _replace(original: pathlib.Path, replacement: pathlib.Path) -> None:
    replacement.replace(original)


class FfmpegUpscaler:
    """Local fallback: a single Lanczos rescale, no model, no GPU."""

    name = "ffmpeg"

    def upscale(
        self, shot: str | pathlib.Path, *, target: tuple[int, int] = (TARGET_WIDTH, TARGET_HEIGHT)
    ) -> UpscaleResult:
        path = pathlib.Path(shot)
        before = probe_media(path)
        if not needs_upscale(before.width, before.height, target):
            return UpscaleResult(
                path=str(path),
                method="none",
                upscaled=False,
                source_width=before.width,
                source_height=before.height,
                width=before.width,
                height=before.height,
            )
        staged = path.with_name(f"{path.stem}.upscaled{path.suffix}")
        _reencode(path, staged, target=target)
        _replace(path, staged)
        after = probe_media(path)
        return UpscaleResult(
            path=str(path),
            method="ffmpeg",
            upscaled=True,
            source_width=before.width,
            source_height=before.height,
            width=after.width,
            height=after.height,
        )


class RealEsrganUpscaler:
    """Real-ESRGAN adapter: ncnn-vulkan binary or the Kaggle GPU script."""

    name = "realesrgan"

    def __init__(
        self,
        *,
        binary: str | None = None,
        args: str | None = None,
        environ: Mapping[str, str] | None = None,
        fps: int = TARGET_FPS,
    ) -> None:
        env = os.environ if environ is None else environ
        self._binary = binary or env.get(REALESRGAN_BIN_ENV)
        self._args = args or env.get(REALESRGAN_ARGS_ENV) or DEFAULT_REALESRGAN_ARGS
        self._fps = fps

    def _command(self, frames_in: pathlib.Path, frames_out: pathlib.Path) -> list[str]:
        if not self._binary:
            raise UpscaleError(
                f"{REALESRGAN_BIN_ENV} is not set; Real-ESRGAN needs the ncnn-vulkan binary "
                "(realesrgan-ncnn-vulkan) or the Kaggle GPU script before it can upscale"
            )
        template = shlex.split(self._args)
        filled = [
            token.replace("{in}", str(frames_in)).replace("{out}", str(frames_out))
            for token in template
        ]
        return [self._binary, *filled]

    def upscale(
        self, shot: str | pathlib.Path, *, target: tuple[int, int] = (TARGET_WIDTH, TARGET_HEIGHT)
    ) -> UpscaleResult:
        path = pathlib.Path(shot)
        before = probe_media(path)
        if not needs_upscale(before.width, before.height, target):
            return UpscaleResult(
                path=str(path),
                method="none",
                upscaled=False,
                source_width=before.width,
                source_height=before.height,
                width=before.width,
                height=before.height,
            )

        with tempfile.TemporaryDirectory(prefix="cine-esrgan-") as work:
            frames_in = pathlib.Path(work) / "in"
            frames_out = pathlib.Path(work) / "out"
            frames_in.mkdir()
            frames_out.mkdir()
            run_media_command(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-i",
                    str(path),
                    "-vf",
                    f"fps={self._fps}",
                    str(frames_in / "%06d.png"),
                ]
            )
            command = self._command(frames_in, frames_out)
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                raise UpscaleError(
                    f"Real-ESRGAN failed ({completed.returncode}): "
                    f"{(completed.stderr or completed.stdout)[-400:]}"
                )
            produced: Sequence[pathlib.Path] = sorted(frames_out.glob("*.png"))
            if not produced:
                raise UpscaleError("Real-ESRGAN produced no frames")
            staged = path.with_name(f"{path.stem}.upscaled{path.suffix}")
            run_media_command(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-framerate",
                    str(self._fps),
                    "-i",
                    str(frames_out / "%06d.png"),
                    "-vf",
                    _fit_filter(target),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(staged),
                ]
            )
        _replace(path, staged)
        after = probe_media(path)
        if (after.width, after.height) != target:
            raise UpscaleError(
                f"Real-ESRGAN output is {after.width}x{after.height}, not "
                f"{target[0]}x{target[1]}"
            )
        return UpscaleResult(
            path=str(path),
            method="realesrgan",
            upscaled=True,
            source_width=before.width,
            source_height=before.height,
            width=after.width,
            height=after.height,
        )


def build_upscaler(kind: str, *, environ: Mapping[str, str] | None = None) -> Upscaler | None:
    """`none` disables upscaling; `auto` prefers Real-ESRGAN when it is configured."""
    if kind == "none":
        return None
    if kind == "ffmpeg":
        return FfmpegUpscaler()
    if kind == "realesrgan":
        return RealEsrganUpscaler(environ=environ)
    if kind == "auto":
        env = os.environ if environ is None else environ
        return RealEsrganUpscaler(environ=env) if env.get(REALESRGAN_BIN_ENV) else FfmpegUpscaler()
    raise MediaError(f"Unknown upscaler {kind!r}; use auto, realesrgan, ffmpeg or none")
