"""Command-line entry point for foundation diagnostics and the first vertical slice."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from pydantic import ValidationError

from engine.config import ConfigError, list_accounts, load_account, validate_configuration
from engine.contracts import AccountId
from engine.edit.render import MediaError
from engine.orchestrator import PipelineError, PipelineRequest, run_pipeline
from engine.toolchain import diagnose, validate_toolchain_manifest
from engine.vertical_slice import SliceError, SliceRequest, run_slice
from engine.voice_probe import (
    PROBE_DIR,
    VoiceProbeError,
    VoiceProbeRequest,
    run_probe,
)


def _emit(value: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        return
    for key, item in value.items():
        if isinstance(item, list) and item and isinstance(item[0], dict):
            print(f"{key}:")
            for entry in item:
                print("  - " + json.dumps(entry, ensure_ascii=False, sort_keys=True))
            continue
        print(f"{key}: {item}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cinematic-engine")
    parser.add_argument("--config-dir", type=pathlib.Path)
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Inspect local tools without exposing secrets")
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when the image profile is missing a required module or binary",
    )
    doctor.add_argument(
        "--profile",
        default="core",
        help="Image profile to require with --strict (see image_profiles in config/toolchain.yaml)",
    )

    validate = sub.add_parser("validate-config", help="Validate DNA account separation and references")
    validate.add_argument("--json", action="store_true")

    toolchain = sub.add_parser("validate-toolchain", help="Validate the pinned tool manifest")
    toolchain.add_argument("--json", action="store_true")

    accounts = sub.add_parser("accounts", help="List configured accounts")
    accounts.add_argument("--json", action="store_true")

    probe = sub.add_parser(
        "probe-voices",
        help="Audit (default, offline) or audition (--live) the TTS model and voice before locking",
    )
    probe.add_argument(
        "--account",
        action="append",
        choices=[a.value for a in AccountId],
        help="Repeatable; defaults to both accounts",
    )
    probe.add_argument(
        "--live",
        action="store_true",
        help="Render one sample per account with the real Gemini key (spends credit)",
    )
    probe.add_argument("--voice", default=None, help="Prebuilt voice to audition or preview")
    probe.add_argument(
        "--model", default=None, help="Pin a model from the probe order instead of walking it"
    )
    probe.add_argument("--output-dir", type=pathlib.Path, help=f"Defaults to {PROBE_DIR}")
    probe.add_argument("--strict", action="store_true", help="Exit 1 while a profile is unlocked")
    probe.add_argument("--json", action="store_true")

    slice_cmd = sub.add_parser(
        "run-vertical-slice",
        help="Render a synthetic 5-8s vertical MP4, gate it, and keep a resumable manifest",
    )
    slice_cmd.add_argument(
        "--account", default=AccountId.PSYCHOLOGY.value, choices=[a.value for a in AccountId]
    )
    slice_cmd.add_argument("--output-dir", type=pathlib.Path, help="Defaults to runs/<run-id>")
    slice_cmd.add_argument("--run-id", default="slice-demo")
    slice_cmd.add_argument("--duration", type=float, default=6.0, help="Seconds, 5-8")
    slice_cmd.add_argument(
        "--silent",
        action="store_true",
        help="Render silence instead of a tone; the quality gate then allows it",
    )
    slice_cmd.add_argument("--no-resume", action="store_true", help="Ignore an existing manifest")
    slice_cmd.add_argument("--preset", default="veryfast", help="libx264 preset")
    slice_cmd.add_argument("--json", action="store_true")

    pipeline = sub.add_parser(
        "run-pipeline",
        help="Run the full chain (write -> shots -> cut -> gates -> approval -> delivery)",
    )
    pipeline.add_argument(
        "--account", default=AccountId.PSYCHOLOGY.value, choices=[a.value for a in AccountId]
    )
    pipeline.add_argument("--output-dir", type=pathlib.Path, help="Defaults to runs/<run-id>")
    pipeline.add_argument(
        "--run-id",
        default=None,
        help="Defaults to <account>-local, so the two accounts never share a run directory",
    )
    pipeline.add_argument("--brief", default=None, help="Story brief for the writing stage")
    pipeline.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Test clip of 5-8 s; omit to publish at the narration length (60-120 s)",
    )
    pipeline.add_argument(
        "--live",
        action="store_true",
        help="Use Reactor, Cloudflare and Telegram (needs keys); the writer follows --script-mode",
    )
    pipeline.add_argument("--allow-fallback", action="store_true", help="Allow the Kokoro fallback")
    pipeline.add_argument("--approval", default="approved", choices=["approved", "rejected"])
    pipeline.add_argument("--rejection-reason", default=None)
    pipeline.add_argument(
        "--no-references",
        action="store_true",
        help="Skip the character and scene reference images before shooting",
    )
    pipeline.add_argument(
        "--upscaler",
        default="auto",
        choices=["auto", "realesrgan", "ffmpeg", "none"],
        help="auto prefers Real-ESRGAN when REALESRGAN_BIN is set, else FFmpeg",
    )
    pipeline.add_argument(
        "--script-mode",
        default="auto",
        choices=["auto", "gemini", "ollama", "stub", "file"],
        help="auto: stub offline, Gemini (or Ollama) live; stub/file skip both writers",
    )
    pipeline.add_argument(
        "--script-file",
        default=None,
        help="Script JSON to replay; only with --script-mode file",
    )
    pipeline.add_argument("--no-resume", action="store_true")
    pipeline.add_argument("--preset", default="veryfast")
    pipeline.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exit_code = 0
    try:
        if args.command == "doctor":
            result = diagnose(args.config_dir, profile=args.profile if args.strict else None)
        elif args.command == "validate-config":
            result = validate_configuration(args.config_dir)
        elif args.command == "validate-toolchain":
            result = validate_toolchain_manifest(args.config_dir)
        elif args.command == "accounts":
            result = {
                account_id: load_account(account_id, args.config_dir)["name"]
                for account_id in list_accounts(args.config_dir)
            }
        elif args.command == "probe-voices":
            request = VoiceProbeRequest(
                accounts=tuple(AccountId(value) for value in args.account)
                if args.account
                else tuple(AccountId),
                live=args.live,
                voice=args.voice,
                model=args.model,
                output_dir=args.output_dir or PROBE_DIR,
            )
            result = run_probe(request, config_dir=args.config_dir)
            if args.strict and not result["ok"]:
                exit_code = 1
        elif args.command == "run-vertical-slice":
            request = SliceRequest(
                account=AccountId(args.account),
                output_dir=args.output_dir or pathlib.Path("runs") / args.run_id,
                run_id=args.run_id,
                duration_seconds=args.duration,
                silent=args.silent,
                resume=not args.no_resume,
                preset=args.preset,
            )
            result = run_slice(request)
            exit_code = 0 if result["ok"] else 1
        elif args.command == "run-pipeline":
            run_id = args.run_id or f"{args.account}-local"
            values = {
                "account": AccountId(args.account),
                "output_dir": args.output_dir or pathlib.Path("runs") / run_id,
                "run_id": run_id,
                "duration_seconds": args.duration,
                "offline": not args.live,
                "allow_fallback": args.allow_fallback,
                "approval": args.approval,
                "references": not args.no_references,
                "upscaler": args.upscaler,
                "script_mode": args.script_mode,
                "resume": not args.no_resume,
                "preset": args.preset,
            }
            if args.script_file is not None:
                values["script_file"] = args.script_file
            if args.brief is not None:
                values["brief"] = args.brief
            if args.rejection_reason is not None:
                values["rejection_reason"] = args.rejection_reason
            result = run_pipeline(PipelineRequest(**values))
            if result["waiting_approval"]:
                exit_code = 4
            else:
                exit_code = 0 if result["ok"] else 1
        else:  # pragma: no cover - argparse enforces the commands above
            raise AssertionError(args.command)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (SliceError, PipelineError, VoiceProbeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except MediaError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    except ValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _emit(result, args.json)
    if args.command == "doctor" and args.strict:
        strict = result["strict"]
        if not strict["ok"]:
            missing = [
                *(f"module {module}" for module in strict["missing_modules"]),
                *(f"binary {binary}" for binary in strict["missing_binaries"]),
            ]
            print(
                f"ERROR: image profile '{strict['profile']}' is missing: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
