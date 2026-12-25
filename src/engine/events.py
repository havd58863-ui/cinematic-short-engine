"""Append-only run events and one atomic status snapshot, for a monitor to read.

The manifest is the contract; these two files are the observability surface:
`events.jsonl` keeps every stage transition in order, `status.json` always holds
the current picture in one read. Both are plain files so a static page can
serve them without a database or a running service.
"""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
from collections.abc import Mapping
from typing import Any

EVENTS_NAME = "events.jsonl"
STATUS_NAME = "status.json"


def write_atomic(path: pathlib.Path, text: str) -> pathlib.Path:
    """Write beside the target, then rename: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        with handle as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(handle.name, path)
    except BaseException:
        pathlib.Path(handle.name).unlink(missing_ok=True)
        raise
    return path


def record_event(output: pathlib.Path, event: Mapping[str, Any]) -> pathlib.Path:
    path = pathlib.Path(output) / EVENTS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(event), sort_keys=True) + "\n")
    return path


def read_events(output: pathlib.Path) -> list[dict[str, Any]]:
    path = pathlib.Path(output) / EVENTS_NAME
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_status(output: pathlib.Path, status: Mapping[str, Any]) -> pathlib.Path:
    path = pathlib.Path(output) / STATUS_NAME
    return write_atomic(path, json.dumps(dict(status), indent=2, sort_keys=True) + "\n")


def read_status(output: pathlib.Path) -> dict[str, Any] | None:
    path = pathlib.Path(output) / STATUS_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
