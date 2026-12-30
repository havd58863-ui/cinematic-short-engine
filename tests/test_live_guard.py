"""A live run may not spend real credit on the synthetic stub script."""

from __future__ import annotations

import pathlib

import pytest

from engine.contracts import AccountId
from engine.orchestrator import PipelineError, PipelineRequest, run_pipeline


def test_a_live_run_with_the_stub_writer_is_refused_before_any_call(
    tmp_path: pathlib.Path,
) -> None:
    request = PipelineRequest(
        account=AccountId.PSYCHOLOGY,
        output_dir=tmp_path / "run",
        run_id="live-stub-guard",
        offline=False,
        script_mode="stub",
    )

    with pytest.raises(PipelineError, match="stub"):
        run_pipeline(request)

    assert not (tmp_path / "run").exists()
