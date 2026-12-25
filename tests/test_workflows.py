"""The manual run workflow must stay manual, per-account serialized and secret-tight."""

import pathlib

import pytest
import yaml

WORKFLOW = pathlib.Path(".github/workflows/run-pipeline.yml")
LIVE_SECRETS = (
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_TOKEN",
    "GEMINI_API_KEY",
    "REACTOR_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML reads the bare `on:` key as boolean True.
    return workflow[True] if True in workflow else workflow["on"]


def test_the_only_trigger_is_a_manual_dispatch(workflow: dict) -> None:
    assert list(_triggers(workflow)) == ["workflow_dispatch"]


def test_every_requested_input_exists_with_a_safe_default(workflow: dict) -> None:
    inputs = _triggers(workflow)["workflow_dispatch"]["inputs"]

    assert list(inputs) == [
        "account",
        "mode",
        "duration",
        "brief",
        "run_id",
        "allow_fallback",
        "no_references",
        "upscaler",
    ]
    assert inputs["account"]["options"] == ["account_01_psychology", "account_02_storytelling"]
    assert inputs["mode"]["options"] == ["offline", "live"]
    assert inputs["mode"]["default"] == "offline"
    assert inputs["upscaler"]["options"] == ["auto", "realesrgan", "ffmpeg", "none"]
    assert inputs["allow_fallback"]["default"] is False
    assert inputs["no_references"]["default"] is False


def test_runs_are_serialized_per_account_without_cancelling(workflow: dict) -> None:
    concurrency = workflow["concurrency"]

    assert concurrency["group"] == "cinematic-${{ inputs.account }}"
    assert concurrency["cancel-in-progress"] is False


def test_the_job_has_read_only_permissions(workflow: dict) -> None:
    assert workflow["permissions"] == {"contents": "read"}


def test_the_offline_run_gets_no_network_and_no_secrets(workflow: dict) -> None:
    steps = workflow["jobs"]["run"]["steps"]
    run_step = next(step for step in steps if step.get("name") == "Run the pipeline in the core image")
    script = run_step["run"]

    assert "--network none" in script
    assert "isolation=(--env-file" in script
    assert "secrets." not in script


def test_every_secret_is_used_only_under_the_live_guard(workflow: dict) -> None:
    steps = workflow["jobs"]["run"]["steps"]
    used: list[str] = []
    for step in steps:
        text = yaml.safe_dump(step)
        if "secrets." not in text:
            continue
        assert step.get("if") == "inputs.mode == 'live'", step.get("name")
        used.extend(secret for secret in LIVE_SECRETS if secret in text)

    assert sorted(used) == sorted(LIVE_SECRETS)


def test_the_six_secret_names_are_loop_checked_without_echoing(workflow: dict) -> None:
    steps = workflow["jobs"]["run"]["steps"]
    prepare = next(step for step in steps if step.get("name") == "Prepare the live environment file")
    script = prepare["run"]

    for name in LIVE_SECRETS:
        assert name in script
    assert "printenv" in script
    assert "chmod 600" in script
    value_lines = [line.strip() for line in script.splitlines() if '"$value"' in line]
    printed = [line for line in value_lines if not line.startswith(("if ", "printf"))]
    assert printed == []
    assert 'printf \'%s=%s\\n\' "$name" "$value" >> "$RUNNER_TEMP/live.env"' in value_lines


def test_a_live_run_refuses_an_unlocked_voice_before_spending(workflow: dict) -> None:
    steps = workflow["jobs"]["run"]["steps"]
    names = [step.get("name") for step in steps]
    gate = steps[names.index("Check the voice profile is locked")]

    assert gate["if"] == "inputs.mode == 'live'"
    assert names.index(gate["name"]) < names.index("Run the pipeline in the core image")
    assert "probe-voices --strict" in gate["run"]
    assert "--network none" in gate["run"]


def test_the_run_outputs_are_uploaded_even_after_a_failure(workflow: dict) -> None:
    steps = workflow["jobs"]["run"]["steps"]
    upload = next(step for step in steps if step.get("name") == "Upload the run outputs")

    assert upload["if"] == "always()"
    assert upload["uses"].startswith("actions/upload-artifact@")
    for name in ("run_manifest.json", "events.jsonl", "status.json", "quality.json"):
        assert name in upload["with"]["path"]


def test_the_job_fails_only_at_the_end_so_artifacts_survive(workflow: dict) -> None:
    names = [step.get("name") for step in workflow["jobs"]["run"]["steps"]]

    assert names.index("Upload the run outputs") < names.index("Fail when the pipeline did not succeed")
    last = workflow["jobs"]["run"]["steps"][-1]
    assert last["name"] == "Fail when the pipeline did not succeed"
    assert last["if"] == "env.PIPELINE_EXIT != '0'"
