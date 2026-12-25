"""One run per output directory: a second process is refused, never interleaved.

The manifest is a single file, so two runs on the same directory would overwrite
each other's stage state. `flock` on a lock file makes that impossible; the lock
is released by the OS even when the process crashes.
"""

from __future__ import annotations

import contextlib
import fcntl
import pathlib
from collections.abc import Iterator

LOCK_NAME = ".run.lock"


class RunLockedError(RuntimeError):
    """Another process is already writing this run directory."""


@contextlib.contextmanager
def run_lock(output: pathlib.Path) -> Iterator[pathlib.Path]:
    output = pathlib.Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / LOCK_NAME
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunLockedError(
                f"{output} is already being written by another run; "
                "wait for it or use a different --run-id"
            ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"{pathlib.Path.cwd()}\n")
        handle.flush()
        yield path
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
