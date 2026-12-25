"""Shot checks and the local stub; the Reactor contract lives in test_reactor.py."""

import pathlib
from collections.abc import Callable

from engine.contracts import AccountId
from engine.visuals.checks import check_shot
from engine.visuals.shots import ShotRequest, StubShotProvider


def _request(tmp_path: pathlib.Path, prompt: str = "A phone glowing face-up in an empty room."):
    return ShotRequest(
        account=AccountId.PSYCHOLOGY,
        shot_id="shot_01",
        prompt=prompt,
        duration_seconds=2.0,
        output_path=tmp_path / "shot.mp4",
    )


def test_check_shot_accepts_a_real_clip(
    tmp_path: pathlib.Path, make_clip: Callable[..., pathlib.Path]
) -> None:
    clip = make_clip(tmp_path / "ok.mp4", seconds=2.0)
    result = check_shot(clip)
    assert result.ok, result.issues
    assert result.mean_luma > 10
    assert result.luma_stddev > 2


def test_check_shot_names_missing_empty_and_unreadable_files(tmp_path: pathlib.Path) -> None:
    missing = check_shot(tmp_path / "absent.mp4")
    assert not missing.ok
    assert "missing" in missing.issues[0]

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"x")
    assert "empty" in check_shot(empty).issues[0]

    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"not a video at all" * 200)
    assert any("unreadable" in issue for issue in check_shot(garbage).issues)


def test_check_shot_rejects_black_and_flat_frames(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    black = make_video(tmp_path / "black.mp4", color="0x000000", seconds=2.0)
    assert any("black" in issue for issue in check_shot(black).issues)

    flat = make_video(tmp_path / "flat.mp4", color="0x808080", seconds=2.0)
    assert any("flat" in issue for issue in check_shot(flat).issues)


def test_check_shot_rejects_the_wrong_shape(
    tmp_path: pathlib.Path, make_video: Callable[..., pathlib.Path]
) -> None:
    small = make_video(tmp_path / "small.mp4", size="720x1280", seconds=2.0)
    assert any("resolution" in issue for issue in check_shot(small).issues)


def test_stub_provider_produces_a_checked_shot(tmp_path: pathlib.Path) -> None:
    provider = StubShotProvider(preset="ultrafast")
    result = provider.generate(_request(tmp_path))
    assert result.provider == "stub"
    assert result.check.ok, result.check.issues
    assert (tmp_path / "shot.mp4").stat().st_size > 0
