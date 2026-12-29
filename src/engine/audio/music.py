"""Background music for one video: the account's own query, a licensed file, a written record.

The bed is chosen from `config/audio_assets.yaml` per account, so the two accounts
never share a mood, and the mix levels travel with the choice. A skipped bed is a
first-class result: the renderer then ships without music and the manifest says why.
"""

from __future__ import annotations

import json
import pathlib

from pydantic import Field

from engine.audio.library import AudioAsset, LicensedAudioLibrary
from engine.config import load_audio_assets_config
from engine.contracts import StrictModel

MUSIC_DIR = "music"
MUSIC_RECORD = "music.json"


class MusicSelection(StrictModel):
    status: str = Field(pattern="^(selected|skipped)$")
    reason: str | None = None
    asset: AudioAsset | None = None
    gain_db: float
    fade_in_seconds: float
    fade_out_seconds: float
    ducking: str = Field(pattern="^(sidechain|static)$")


def select_music(
    account: str,
    *,
    output_dir: str | pathlib.Path,
    offline: bool = True,
    library: LicensedAudioLibrary | None = None,
    config_dir: str | pathlib.Path | None = None,
) -> MusicSelection:
    """Pick one licensed bed for this account, or record why the video ships silent."""
    music = load_audio_assets_config(config_dir)["music"]
    levels = {
        "gain_db": music["bed_gain_db"],
        "fade_in_seconds": music["fade_in_seconds"],
        "fade_out_seconds": music["fade_out_seconds"],
        "ducking": music["ducking"],
    }
    directory = pathlib.Path(output_dir)
    query = music["queries"].get(str(account))
    if not query:
        selection = MusicSelection(
            status="skipped",
            reason=f"{account} has no music query; a bed is never borrowed from another account",
            **levels,
        )
    else:
        library = library or LicensedAudioLibrary(offline=offline, config_dir=config_dir)
        picked = library.fetch(
            kind="music",
            query=query,
            destination_dir=directory / MUSIC_DIR,
            min_seconds=music["min_seconds"],
        )
        selection = MusicSelection(status=picked.status, reason=picked.reason, asset=picked.asset, **levels)
    _record(directory / MUSIC_RECORD, selection)
    return selection


def _record(path: pathlib.Path, selection: MusicSelection) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(selection.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
