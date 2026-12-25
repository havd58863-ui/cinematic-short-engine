"""Reference images before shooting, and the HD lift that only happens when needed."""

import pathlib
import stat
from collections.abc import Callable

import pytest

from engine.contracts import AccountId, Storyboard, StoryboardShot
from engine.edit.render import MediaError
from engine.qa.gates import probe_media
from engine.visuals.references import (
    REFERENCES_DIR,
    REFERENCES_NAME,
    ReferenceImage,
    ReferenceRequest,
    StubReferenceProvider,
    ensure_references,
    reference_requests,
    references_for_shot,
)
from engine.visuals.upscale import (
    FfmpegUpscaler,
    RealEsrganUpscaler,
    UpscaleError,
    build_upscaler,
    needs_upscale,
)


def _storyboard() -> Storyboard:
    return Storyboard(
        account=AccountId.PSYCHOLOGY,
        shots=[
            StoryboardShot(
                index=0,
                name="shot_01_hook",
                prompt="A phone glowing face-up in an empty room at night.",
                duration_seconds=2.0,
            ),
            StoryboardShot(
                index=1,
                name="shot_02_mechanism",
                prompt="A hand hovering over the screen, undecided.",
                duration_seconds=2.0,
            ),
        ],
    )


def test_the_plan_is_one_character_and_one_scene_per_shot(tmp_path: pathlib.Path) -> None:
    requests = reference_requests(_storyboard(), output_dir=tmp_path)

    assert [request.role for request in requests] == ["character", "scene", "scene"]
    assert requests[0].shot_id is None
    assert requests[1].shot_id == "shot_01_hook"
    assert requests[0].output_path == tmp_path / REFERENCES_DIR / "character.png"
    assert requests[2].output_path.name == "shot_02_mechanism_scene.png"


def test_the_stub_renders_real_reference_images(tmp_path: pathlib.Path) -> None:
    provider = StubReferenceProvider()
    image = provider.create(
        ReferenceRequest(
            account=AccountId.PSYCHOLOGY,
            role="character",
            prompt="Recurring protagonist for the psychology account.",
            output_path=tmp_path / "character.png",
        )
    )

    assert image.provider == "stub"
    assert (image.width, image.height) == (1080, 1920)
    probe = probe_media(pathlib.Path(image.path))
    assert (probe.width, probe.height) == (1080, 1920)


class CountingProvider:
    name = "counting"

    def __init__(self) -> None:
        self.calls: list[ReferenceRequest] = []
        self._inner = StubReferenceProvider()

    def create(self, request: ReferenceRequest) -> ReferenceImage:
        self.calls.append(request)
        return self._inner.create(request)


def test_ensure_references_reuses_what_is_already_on_disk(tmp_path: pathlib.Path) -> None:
    provider = CountingProvider()

    first = ensure_references(_storyboard(), output_dir=tmp_path, provider=provider)
    second = ensure_references(_storyboard(), output_dir=tmp_path, provider=provider)

    assert len(first) == 3
    assert len(provider.calls) == 3
    assert [image.path for image in first] == [image.path for image in second]
    assert (tmp_path / REFERENCES_NAME).is_file()


def test_shot_references_are_the_character_then_its_own_scene(tmp_path: pathlib.Path) -> None:
    images = ensure_references(
        _storyboard(), output_dir=tmp_path, provider=StubReferenceProvider()
    )

    attached = references_for_shot(images, "shot_02_mechanism")

    assert len(attached) == 2
    assert attached[0].name == "character.png"
    assert attached[1].name == "shot_02_mechanism_scene.png"


def test_needs_upscale_only_below_the_master() -> None:
    assert needs_upscale(540, 960, (1080, 1920)) is True
    assert needs_upscale(1080, 1920, (1080, 1920)) is False
    assert needs_upscale(1080, 1080, (1080, 1920)) is True


def test_the_ffmpeg_fallback_skips_hd_and_lifts_small_shots(
    tmp_path: pathlib.Path, make_clip: Callable[..., pathlib.Path]
) -> None:
    upscaler = FfmpegUpscaler()
    hd = make_clip(tmp_path / "hd.mp4", seconds=1.0)
    small = make_clip(tmp_path / "small.mp4", size="540x960", seconds=1.0)

    skipped = upscaler.upscale(hd)
    assert skipped.method == "none"
    assert skipped.upscaled is False
    assert (skipped.source_width, skipped.source_height) == (1080, 1920)

    lifted = upscaler.upscale(small)
    assert lifted.method == "ffmpeg"
    assert lifted.upscaled is True
    assert (lifted.source_width, lifted.source_height) == (540, 960)
    probe = probe_media(small)
    assert (probe.width, probe.height) == (1080, 1920)


def test_real_esrgan_refuses_without_a_binary(
    tmp_path: pathlib.Path, make_clip: Callable[..., pathlib.Path]
) -> None:
    upscaler = RealEsrganUpscaler(environ={})
    hd = make_clip(tmp_path / "hd.mp4", seconds=1.0)
    assert upscaler.upscale(hd).method == "none"

    small = make_clip(tmp_path / "small.mp4", size="540x960", seconds=1.0)
    with pytest.raises(UpscaleError, match="REALESRGAN_BIN"):
        upscaler.upscale(small)


FAKE_ESRGAN = """#!/usr/bin/env python3
import pathlib
import subprocess
import sys

args = sys.argv[1:]
source = pathlib.Path(args[args.index("-i") + 1])
target = pathlib.Path(args[args.index("-o") + 1])
for frame in sorted(source.glob("*.png")):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(frame),
         "-vf", "scale=iw*4:ih*4", "-frames:v", "1", str(target / frame.name)],
        check=True,
        capture_output=True,
    )
"""


def test_real_esrgan_upscales_frames_and_re_encodes(
    tmp_path: pathlib.Path, make_clip: Callable[..., pathlib.Path]
) -> None:
    script = tmp_path / "fake-esrgan"
    script.write_text(FAKE_ESRGAN, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    upscaler = RealEsrganUpscaler(
        binary=str(script), args="-i {in} -o {out}", environ={}
    )
    small = make_clip(tmp_path / "small.mp4", size="270x480", seconds=1.0)

    result = upscaler.upscale(small)

    assert result.method == "realesrgan"
    assert result.upscaled is True
    assert (result.source_width, result.source_height) == (270, 480)
    probe = probe_media(small)
    assert (probe.width, probe.height) == (1080, 1920)


def test_the_upscaler_factory_follows_the_environment() -> None:
    assert build_upscaler("none") is None
    assert build_upscaler("ffmpeg").name == "ffmpeg"
    assert build_upscaler("auto", environ={}).name == "ffmpeg"
    assert build_upscaler("auto", environ={"REALESRGAN_BIN": "/opt/esrgan"}).name == "realesrgan"
    with pytest.raises(MediaError, match="Unknown upscaler"):
        build_upscaler("magic")
