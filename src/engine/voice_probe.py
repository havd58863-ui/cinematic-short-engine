"""Audition and lock the TTS model and voice so the first live run cannot fail on nulls.

Two modes, one command:

* the default audit is offline and reads only `config/voices.yaml` — it reports the
  probe order, the voice shortlist, what is still unlocked per account, and the
  exact YAML to paste once the owner has decided;
* `--live` renders one short sample per account with the real Gemini TTS key so the
  owner can listen before locking. It spends credit, so it never runs inside CI.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import Any

from engine.audio.providers import GeminiTTSProvider, VoiceError, VoiceRequest
from engine.brain.transport import Transport
from engine.config import VOICE_ACCOUNT_KEYS, load_voices_config
from engine.contracts import AccountId, StrictModel

PROBE_DIR = pathlib.Path("runs") / "voice-probe"
SAMPLE_NAME = "voice_sample.wav"
SAMPLE_TEXT = (
    "Attention narrows under uncertainty. "
    "You do not decide to wait; the waiting decides for you. "
    "This is the voice the channel will speak in."
)


class VoiceProbeError(RuntimeError):
    """The probe cannot run as requested (unknown voice, missing key, unusable reply)."""


class VoiceProbeRequest(StrictModel):
    accounts: tuple[AccountId, ...] = tuple(AccountId)
    live: bool = False
    voice: str | None = None
    model: str | None = None
    output_dir: pathlib.Path = PROBE_DIR
    timeout: float = 90.0


def _lock_snippet(voice_key: str, voice: str, model: str) -> list[str]:
    return [f"voices.yaml#{voice_key}:", f"  model: {model}", f"  voice_name: {voice}"]


def _account_audit(
    account_id: AccountId,
    voice_key: str,
    profile: dict[str, Any],
    engines: dict[str, Any],
) -> dict[str, Any]:
    probe_order: list[str] = engines["model_probe_order"]
    candidates: list[str] = engines["audition_candidates"]
    locked_model = profile["model"]
    locked_voice = profile["voice_name"]
    # A null voice_name is fatal for the voice stage; a null model is not, because the
    # provider walks the probe order and reports which model answered.
    blockers: list[str] = []
    if locked_voice is None:
        blockers.append(
            f"voice_name is null; audition one of {candidates} before the first live run"
        )
    notes: list[str] = []
    if locked_model is None:
        notes.append(
            f"model is null; the provider walks the probe order {probe_order} and reports the "
            "model that answered, so lock it from the audition result"
        )
    return {
        "account": account_id.value,
        "voice_key": voice_key,
        "engine": profile["engine"],
        "model": locked_model,
        "voice_name": locked_voice,
        "locked": not blockers,
        "blockers": blockers,
        "notes": notes,
        "will_use_model": locked_model or probe_order[0],
        "audition_candidates": candidates,
        "lock_snippet": _lock_snippet(
            voice_key, locked_voice or candidates[0], locked_model or probe_order[0]
        ),
    }


def audit_voices(
    config_dir: str | pathlib.Path | None = None, accounts: tuple[AccountId, ...] = tuple(AccountId)
) -> dict[str, Any]:
    """Read-only view of what `probe-voices` needs before a live run can lock a voice."""
    config = load_voices_config(config_dir)
    engines = config["engines"]["gemini_tts"]
    reports = [
        _account_audit(
            account_id,
            VOICE_ACCOUNT_KEYS[account_id],
            config["accounts"][account_id.value],
            engines,
        )
        for account_id in accounts
    ]
    return {
        "ok": all(report["locked"] for report in reports),
        "live": False,
        "probe_order": engines["model_probe_order"],
        "prebuilt_voices": engines["prebuilt_voices"],
        "audition_candidates": engines["audition_candidates"],
        "accounts": reports,
        "unlocked": [report["account"] for report in reports if not report["locked"]],
        "next_step": (
            "all profiles are locked; a live run can start"
            if all(report["locked"] for report in reports)
            else "run `probe-voices --live --voice <name>` to audition, then paste the printed "
            "snippet into config/voices.yaml and re-run `validate-config`"
        ),
    }


def run_probe(
    request: VoiceProbeRequest,
    *,
    config_dir: str | pathlib.Path | None = None,
    transport: Transport | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Audit offline, or render audition samples per account when `live` is set."""
    config = load_voices_config(config_dir)
    engines = config["engines"]["gemini_tts"]
    prebuilt: list[str] = engines["prebuilt_voices"]
    if request.voice is not None and request.voice not in prebuilt:
        raise VoiceProbeError(
            f"{request.voice!r} is not a prebuilt Gemini voice; audition one of "
            f"{engines['audition_candidates']}"
        )
    if request.model is not None and request.model not in engines["model_probe_order"]:
        raise VoiceProbeError(
            f"{request.model!r} is not in the probe order {engines['model_probe_order']}"
        )

    if not request.live:
        report = audit_voices(config_dir, request.accounts)
        if request.voice is not None:
            report["requested_voice"] = request.voice
        if request.model is not None:
            report["requested_model"] = request.model
        return report

    try:
        provider = GeminiTTSProvider(
            config, transport=transport, environ=environ, timeout=request.timeout
        )
        provider.api_key()
    except VoiceError as exc:
        raise VoiceProbeError(str(exc)) from exc

    request.output_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    for account_id in request.accounts:
        profile = dict(config["accounts"][account_id.value])
        if request.voice is not None:
            profile["voice_name"] = request.voice
        if profile["voice_name"] is None:
            raise VoiceProbeError(
                f"{account_id.value} has no voice_name yet; pass --voice <name> "
                f"(one of {engines['audition_candidates']})"
            )
        target = request.output_dir / account_id.value / SAMPLE_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        voice_request = VoiceRequest(account=account_id, text=SAMPLE_TEXT, output_path=target)
        result = provider.synthesize(voice_request, profile, model=request.model)
        samples.append(
            {
                "account": account_id.value,
                "path": str(result.path),
                "voice_name": result.voice,
                "model": result.model,
                "attempts": result.attempts,
                "fallback_reason": result.fallback_reason,
                "bytes_written": result.bytes_written,
            }
        )

    return {
        "ok": True,
        "live": True,
        "spent_credit": True,
        "probe_order": engines["model_probe_order"],
        "samples": samples,
        "next_step": "listen to the samples, then paste the lock snippet from `probe-voices` "
        "into config/voices.yaml and re-run `validate-config`",
    }

