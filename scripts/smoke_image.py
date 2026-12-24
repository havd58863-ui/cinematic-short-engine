#!/usr/bin/env python3
"""Import-check the tools an image profile must provide.

`doctor --strict` only proves a module is findable; a shared library can still be
missing (e.g. pedalboard needs libatomic.so.1). This script performs the real
import inside the built image so CI fails instead of shipping a broken image.

Run inside an image: python /app/scripts/smoke_image.py --profile media
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys

from engine.config import ConfigError
from engine.toolchain import load_toolchain, required_tools


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()

    try:
        tools = required_tools(load_toolchain(), args.profile)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    failures: list[str] = []
    for tool in tools:
        tool_id = str(tool.get("id"))
        for module in tool.get("python_modules") or []:
            try:
                importlib.import_module(str(module))
            except Exception as exc:  # noqa: BLE001 - every failure is reported, never hidden
                failures.append(f"{tool_id}: import {module} failed: {type(exc).__name__}: {exc}")
        for binary in tool.get("binaries") or []:
            if shutil.which(str(binary)) is None:
                failures.append(f"{tool_id}: binary {binary} not found on PATH")

    print(
        json.dumps(
            {
                "profile": args.profile,
                "tools": [str(tool.get("id")) for tool in tools],
                "failures": failures,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if failures:
        print(f"ERROR: image profile '{args.profile}' failed its import smoke", file=sys.stderr)
        return 1
    print(f"image profile '{args.profile}' import smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
