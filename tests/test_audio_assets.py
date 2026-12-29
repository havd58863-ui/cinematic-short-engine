"""Licensed music and SFX: licence gate, local file, and a written skip reason offline."""

from __future__ import annotations

import json
import pathlib
import urllib.parse
from collections.abc import Callable

import pytest

from engine.audio.library import (
    LicensedAudioLibrary,
    license_from_url,
    normalise_license,
    probe_audio,
)
from engine.audio.music import MUSIC_RECORD, select_music
from engine.audio.sfx import SFX_RECORD, plan_sfx
from engine.contracts import AccountId

PSYCH = AccountId.PSYCHOLOGY.value
STORY = AccountId.STORYTELLING.value


def _library(stub_transport, *, offline: bool = False) -> LicensedAudioLibrary:
    return LicensedAudioLibrary(
        transport=stub_transport, environ={"UNUSED": "x"}, offline=offline
    )


def _openverse_entry(*, license: str = "by", url: str = "https://cdn.example/audio.mp3") -> dict:
    return {
        "title": "Quiet Signal",
        "creator": "Studio",
        "license": license,
        "license_url": None,
        "url": url,
        "foreign_landing_url": "https://openverse.example/audio/quiet-signal",
    }


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("by", "by"),
        ("CC0", "cc0"),
        ("Creative Commons 0", "cc0"),
        ("Attribution", "by"),
        ("Attribution-ShareAlike 4.0", "by-sa"),
        ("Attribution-NonCommercial 4.0 International", "by-nc"),
        ("Attribution No Derivatives", "by-nd"),
        ("", ""),
    ],
)
def test_licence_spellings_reduce_to_one_code(raw: str, code: str) -> None:
    assert normalise_license(raw) == code


def test_a_licence_url_names_its_code() -> None:
    assert license_from_url("https://creativecommons.org/licenses/by-sa/3.0/") == "by-sa"
    assert license_from_url("https://creativecommons.org/licenses/by-nc-nd/4.0/") == "by-nc-nd"
    assert license_from_url("") == ""


def test_a_licensed_track_is_downloaded_and_probed(
    stub_transport,
    tmp_path: pathlib.Path,
    make_tone: Callable[..., pathlib.Path],
) -> None:
    tone = make_tone(tmp_path / "bed.wav", 2.0)
    stub = stub_transport([{"results": [_openverse_entry()]}, tone.read_bytes()])

    selection = _library(stub).fetch(
        kind="music", query="calm piano", destination_dir=tmp_path / "music", min_seconds=1.0
    )

    assert selection.status == "selected", selection.reason
    assert selection.asset is not None
    assert selection.asset.license == "by"
    assert selection.asset.title == "Quiet Signal"
    path = pathlib.Path(selection.asset.path)
    assert path.is_file()
    assert probe_audio(path) == pytest.approx(2.0, abs=0.05)
    asked = urllib.parse.parse_qs(urllib.parse.urlparse(stub.calls[0]["url"]).query)
    assert set(asked["license"][0].split(",")) == {"cc0", "pdm", "by", "by-sa"}


def test_a_non_commercial_track_is_refused_with_its_reason(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([{"results": [_openverse_entry(license="by-nc")]}])

    selection = _library(stub).fetch(
        kind="music", query="calm piano", destination_dir=tmp_path / "music", min_seconds=1.0
    )

    assert selection.status == "skipped"
    assert selection.asset is None
    assert selection.reason is not None
    assert "not allowed for commercial use" in selection.reason
    # No file was downloaded for a licence that cannot be used.
    assert not list((tmp_path / "music").glob("*")) if (tmp_path / "music").exists() else True


def test_offline_never_fetches_and_never_invents_music(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([])

    selection = _library(stub, offline=True).fetch(
        kind="music", query="calm piano", destination_dir=tmp_path / "music"
    )

    assert selection.status == "skipped"
    assert selection.reason is not None and "offline" in selection.reason
    assert stub.calls == []


def test_a_bed_shorter_than_the_minimum_is_refused(
    stub_transport, tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    tone = make_tone(tmp_path / "short.wav", 2.0)
    stub = stub_transport([{"results": [_openverse_entry()]}, tone.read_bytes()])

    selection = _library(stub).fetch(
        kind="music", query="calm piano", destination_dir=tmp_path / "music", min_seconds=20.0
    )

    assert selection.status == "skipped"
    assert selection.reason is not None and "shorter than" in selection.reason
    assert not list((tmp_path / "music").glob("music-*"))


def test_a_provider_without_its_key_is_named(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([{"results": []}])

    selection = _library(stub).fetch(
        kind="music", query="calm piano", destination_dir=tmp_path / "music"
    )

    assert selection.status == "skipped"
    assert selection.reason is not None
    assert "JAMENDO_CLIENT_ID" in selection.reason


def test_music_uses_the_account_query_and_records_the_credit(
    stub_transport, tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    tone = make_tone(tmp_path / "bed.wav", 21.0)
    stub = stub_transport([{"results": [_openverse_entry(license="by-sa")]}, tone.read_bytes()])
    library = _library(stub)

    selection = select_music(PSYCH, output_dir=tmp_path, offline=False, library=library)

    assert selection.status == "selected", selection.reason
    assert selection.gain_db == pytest.approx(-20.0)
    assert selection.ducking == "sidechain"
    assert selection.asset is not None and selection.asset.license == "by-sa"
    query = urllib.parse.parse_qs(urllib.parse.urlparse(stub.calls[0]["url"]).query)["q"][0]
    assert query == "cinematic ambient piano strings dark minimal"
    record = json.loads((tmp_path / MUSIC_RECORD).read_text(encoding="utf-8"))
    assert record["asset"]["license"] == "by-sa"
    assert record["fade_out_seconds"] == pytest.approx(1.5)


def test_each_account_searches_its_own_mood(stub_transport, tmp_path: pathlib.Path) -> None:
    story = select_music(
        STORY,
        output_dir=tmp_path / "story",
        offline=False,
        library=_library(stub_transport([{"results": []}])),
    )

    assert story.status == "skipped"
    assert story.reason is not None and "JAMENDO_CLIENT_ID" in story.reason
    record = json.loads((tmp_path / "story" / MUSIC_RECORD).read_text(encoding="utf-8"))
    assert record["status"] == "skipped"


def test_an_offline_bed_is_recorded_as_skipped(tmp_path: pathlib.Path) -> None:
    selection = select_music(PSYCH, output_dir=tmp_path, offline=True)

    assert selection.status == "skipped"
    assert selection.reason is not None and "offline" in selection.reason
    record = json.loads((tmp_path / MUSIC_RECORD).read_text(encoding="utf-8"))
    assert record["status"] == "skipped"


def test_a_cue_the_account_forbids_is_dropped_with_a_reason(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    plan = plan_sfx(
        STORY,
        output_dir=tmp_path,
        requested=[("impact", 0.3)],
        offline=False,
        library=_library(stub_transport([])),
    )

    assert plan.cues == []
    assert plan.skipped and "does not allow" in plan.skipped[0]


def test_a_recorded_cue_is_downloaded_under_the_voice(
    stub_transport, tmp_path: pathlib.Path, make_tone: Callable[..., pathlib.Path]
) -> None:
    cue = make_tone(tmp_path / "whoosh.wav", 0.5)
    entry = {
        "id": 7,
        "name": "Air whoosh",
        "username": "recordist",
        "license": "Creative Commons 0",
        "url": "https://freesound.example/s/7/",
        "previews": {"preview-hq-mp3": "https://cdn.example/whoosh.mp3"},
    }
    stub = stub_transport([{"results": [entry]}, cue.read_bytes()])
    library = LicensedAudioLibrary(
        transport=stub,
        environ={"FREESOUND_API_KEY": "token-in-env", "JAMENDO_CLIENT_ID": "jam"},
        offline=False,
    )

    plan = plan_sfx(PSYCH, output_dir=tmp_path, requested=[("whoosh", 2.0)], offline=False, library=library)

    assert len(plan.cues) == 1
    resolved = plan.cues[0]
    assert resolved.name == "whoosh"
    assert resolved.at_seconds == pytest.approx(2.0)
    assert resolved.gain_db == pytest.approx(-14.0)
    assert pathlib.Path(resolved.path).is_file()
    # The cue carries its own credit, not a pointer at another file's record.
    assert resolved.license == "cc0"
    assert resolved.title == "Air whoosh"
    assert resolved.creator == "recordist"
    assert resolved.provider
    assert resolved.source_url
    assert resolved.credit == f'"Air whoosh" by recordist (cc0) — {resolved.source_url}'
    record = json.loads((tmp_path / SFX_RECORD).read_text(encoding="utf-8"))
    cue = record["cues"][0]
    assert cue["name"] == "whoosh"
    assert cue["license"] == "cc0"
    assert cue["creator"] == "recordist"
    assert cue["source_url"] == resolved.source_url
    assert cue["credit"] == resolved.credit
    assert "see music.json credit" not in (tmp_path / SFX_RECORD).read_text(encoding="utf-8")
