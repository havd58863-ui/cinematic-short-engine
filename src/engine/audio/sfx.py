"""Sound effects: real recorded cues only, from a licensed catalogue, never generated.

`plan_sfx` is driven by the cut: a light whoosh may sit under a transition and a soft
impact under the hook, but each one must come from a downloaded, licence-checked
recording and be allowed by the account's own identity. When nothing qualifies — an
offline run, a missing key, no recorded match — the cue is dropped and the reason is
written next to the plan.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence

from pydantic import Field

from engine.audio.library import AudioAsset, LicensedAudioLibrary
from engine.config import load_audio_assets_config
from engine.contracts import StrictModel

SFX_DIR = "sfx"
SFX_RECORD = "sfx.json"


class SfxCue(StrictModel):
    name: str = Field(min_length=1)
    at_seconds: float = Field(ge=0)
    path: str
    gain_db: float
    why: str = Field(min_length=12)
    license: str = Field(min_length=1)
    title: str = Field(min_length=1)
    creator: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    license_url: str | None = None

    @property
    def credit(self) -> str:
        """The line a published description must carry for this cue."""
        return f'"{self.title}" by {self.creator} ({self.license}) — {self.source_url}'


class SfxPlan(StrictModel):
    cues: list[SfxCue] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)


def plan_sfx(
    account: str,
    *,
    output_dir: str | pathlib.Path,
    requested: Sequence[tuple[str, float]] = (),
    offline: bool = True,
    library: LicensedAudioLibrary | None = None,
    config_dir: str | pathlib.Path | None = None,
) -> SfxPlan:
    """Resolve each requested cue to a licensed recording, or record why it is dropped."""
    sfx = load_audio_assets_config(config_dir)["sfx"]
    allowed = sfx["cues"].get(str(account), {})
    directory = pathlib.Path(output_dir)
    library = library or LicensedAudioLibrary(offline=offline, config_dir=config_dir)
    resolved: dict[str, AudioAsset | None] = {}
    cues: list[SfxCue] = []
    skipped: list[str] = []
    for name, at_seconds in requested:
        query = allowed.get(name)
        if not query:
            skipped.append(f"{name} at {at_seconds:.2f}s: {account} does not allow this cue")
            continue
        if name not in resolved:
            picked = library.fetch(
                kind="sfx",
                query=query,
                destination_dir=directory / SFX_DIR,
                min_seconds=0.2,
            )
            resolved[name] = picked.asset
            if picked.asset is None:
                skipped.append(f"{name} at {at_seconds:.2f}s: {picked.reason}")
        asset = resolved[name]
        if asset is None:
            continue
        cues.append(
            SfxCue(
                name=name,
                at_seconds=round(float(at_seconds), 3),
                path=asset.path,
                gain_db=sfx["gain_db"][name],
                why=f"A recorded {name} marks {at_seconds:.2f}s without a generated tone.",
                license=asset.license,
                title=asset.title,
                creator=asset.creator,
                provider=asset.provider,
                source_url=asset.source_url,
                license_url=asset.license_url,
            )
        )
    plan = SfxPlan(cues=cues, skipped=skipped)
    _record(directory / SFX_RECORD, plan)
    return plan


def _record(path: pathlib.Path, plan: SfxPlan) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = plan.model_dump(mode="json")
    for cue, entry in zip(plan.cues, payload["cues"], strict=True):
        entry["credit"] = cue.credit
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
