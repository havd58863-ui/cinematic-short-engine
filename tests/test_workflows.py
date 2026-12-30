"""The manual run workflow must stay manual, per-account serialized and secret-tight."""

import pathlib
import re
import subprocess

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
ACCOUNTS = ("account_01_psychology", "account_02_storytelling")
RUN_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML reads the bare `on:` key as boolean True.
    return workflow[True] if True in workflow else workflow["on"]


def _step(workflow: dict, name: str) -> dict:
    steps = workflow["jobs"]["run"]["steps"]
    return next(step for step in steps if step.get("name") == name)


def _resolve(workflow: dict, tmp_path: pathlib.Path, **inputs: str) -> subprocess.CompletedProcess:
    """Run the real "Resolve and check the inputs" shell with stubbed workflow inputs."""
    inputs.setdefault("script_mode", "stub")
    inputs.setdefault("script_file", "")
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "GITHUB_ENV": str(tmp_path / "github_env"),
        "GITHUB_RUN_NUMBER": inputs.pop("run_number", "7"),
        **{f"INPUT_{key.upper()}": value for key, value in inputs.items()},
    }
    (tmp_path / "github_env").write_text("", encoding="utf-8")
    return subprocess.run(
        ["bash", "-c", _step(workflow, "Resolve and check the inputs")["run"]],
        env=env,
        capture_output=True,
        text=True,
    )


def _resolved(path: pathlib.Path) -> dict[str, str]:
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return dict(pairs)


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
        "script_mode",
        "script_file",
    ]
    assert inputs["account"]["options"] == ["account_01_psychology", "account_02_storytelling"]
    assert inputs["mode"]["options"] == ["offline", "live"]
    assert inputs["mode"]["default"] == "offline"
    assert inputs["upscaler"]["options"] == ["auto", "realesrgan", "ffmpeg", "none"]
    assert inputs["allow_fallback"]["default"] is False
    assert inputs["no_references"]["default"] is False
    assert inputs["script_mode"]["options"] == ["stub", "gemini", "ollama", "file"]
    assert inputs["script_mode"]["default"] == "stub"
    assert inputs["script_file"]["default"] == ""
    assert inputs["duration"]["default"] == "publish"
    assert (
        inputs["duration"]["description"] == "publish = narration length (60-120 s); 5-8 = test clip"
    )


def test_runs_are_serialized_per_account_without_cancelling(workflow: dict) -> None:
    concurrency = workflow["concurrency"]

    assert concurrency["group"] == "cinematic-${{ inputs.account }}"
    assert concurrency["cancel-in-progress"] is False


def test_the_job_has_read_only_permissions(workflow: dict) -> None:
    assert workflow["permissions"] == {"contents": "read"}


@pytest.mark.parametrize("account", ACCOUNTS)
def test_the_default_run_id_passes_the_check_for_every_account(
    workflow: dict, tmp_path: pathlib.Path, account: str
) -> None:
    result = _resolve(
        workflow, tmp_path, account=account, mode="offline", duration="publish", run_id=""
    )

    assert result.returncode == 0, result.stderr
    slug = account.replace("_", "-")
    resolved = _resolved(tmp_path / "github_env")
    assert resolved["RUN_ID"] == f"gh-{slug}-offline-7"
    assert RUN_ID_PATTERN.match(resolved["RUN_ID"])
    assert "_" not in resolved["RUN_ID"]
    assert resolved["RUN_DIR"] == f"runs/{resolved['RUN_ID']}"


@pytest.mark.parametrize("account", ACCOUNTS)
def test_the_default_live_run_id_also_keeps_the_slug_clean(
    workflow: dict, tmp_path: pathlib.Path, account: str
) -> None:
    result = _resolve(
        workflow, tmp_path, account=account, mode="live", duration="8", run_id="",
        script_mode="gemini",
    )

    assert result.returncode == 0, result.stderr
    assert _resolved(tmp_path / "github_env")["RUN_ID"] == (
        f"gh-{account.replace('_', '-')}-live-7"
    )


def test_a_live_stub_run_is_refused_by_the_workflow(
    workflow: dict, tmp_path: pathlib.Path
) -> None:
    result = _resolve(
        workflow, tmp_path, account=ACCOUNTS[0], mode="live", duration="8", run_id="",
        script_mode="stub",
    )

    assert result.returncode != 0
    assert "spend real credit" in result.stdout
    assert (tmp_path / "github_env").read_text(encoding="utf-8") == ""


def test_a_given_run_id_is_kept_as_is(workflow: dict, tmp_path: pathlib.Path) -> None:
    result = _resolve(
        workflow, tmp_path, account=ACCOUNTS[0], mode="offline", duration="5", run_id="my-run-01"
    )

    assert result.returncode == 0, result.stderr
    assert _resolved(tmp_path / "github_env")["RUN_ID"] == "my-run-01"


@pytest.mark.parametrize("run_id", ["bad_run", "Bad-Run", "with space", "../escape", "-", "abc"])
def test_an_invalid_run_id_is_refused(
    workflow: dict, tmp_path: pathlib.Path, run_id: str
) -> None:
    result = _resolve(
        workflow, tmp_path, account=ACCOUNTS[0], mode="offline", duration="6", run_id=run_id
    )

    assert result.returncode == 1
    assert "::error::run_id must" in result.stdout + result.stderr
    assert (tmp_path / "github_env").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("duration", ["4", "9", "", "six", "6.5", "Publish", "60"])
def test_a_duration_that_is_neither_publish_nor_a_test_clip_is_refused(
    workflow: dict, tmp_path: pathlib.Path, duration: str
) -> None:
    result = _resolve(
        workflow, tmp_path, account=ACCOUNTS[0], mode="offline", duration=duration, run_id=""
    )

    assert result.returncode == 1
    assert (
        "duration must be 5, 6, 7 or 8 seconds (test clip), or publish"
        in result.stdout + result.stderr
    )


def test_a_publish_run_passes_the_input_check(workflow: dict, tmp_path: pathlib.Path) -> None:
    result = _resolve(
        workflow, tmp_path, account=ACCOUNTS[0], mode="offline", duration="publish", run_id=""
    )

    assert result.returncode == 0, result.stderr
    assert _resolved(tmp_path / "github_env")["RUN_DIR"] == "runs/gh-account-01-psychology-offline-7"


def test_only_a_test_clip_passes_a_duration_to_the_container(workflow: dict) -> None:
    script = _step(workflow, "Run the pipeline in the core image")["run"]

    assert '[ "$DURATION" != "publish" ] && args+=(--duration "$DURATION")' in script
    duration_lines = [line for line in script.splitlines() if "--duration" in line]
    assert len(duration_lines) == 1


def test_the_offline_run_gets_no_network_and_no_secrets(workflow: dict) -> None:
    script = _step(workflow, "Run the pipeline in the core image")["run"]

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
    upload = _step(workflow, "Upload the run outputs")

    assert upload["if"] == "always()"
    assert upload["uses"].startswith("actions/upload-artifact@")
    for name in (
        "run_manifest.json",
        "events.jsonl",
        "status.json",
        "quality.json",
        "final.mp4",
        "script.json",
        "voice_mastered.wav",
        "references/",
        "storyboard.json",
        "edl.json",
        "cues.json",
        "shots.json",
        "shots/",
        "music.json",
        "sfx.json",
        "approvals.jsonl",
    ):
        assert name in upload["with"]["path"]
    assert upload["with"]["retention-days"] == 30


def test_the_artifact_paths_never_collapse_to_the_filesystem_root(workflow: dict) -> None:
    upload = _step(workflow, "Upload the run outputs")
    paths = [line.strip() for line in upload["with"]["path"].splitlines() if line.strip()]

    assert all(not path.startswith("/") for path in paths)
    assert all(not path.startswith("#") for path in paths)
    run_files = [path for path in paths if not path.startswith("${{ runner.temp }}")]
    assert len(run_files) == 16
    assert "${{ env.RUN_DIR || 'runs/manual-run' }}/final.mp4" in run_files
    assert "${{ env.RUN_DIR || 'runs/manual-run' }}/script.json" in run_files
    assert "${{ env.RUN_DIR || 'runs/manual-run' }}/voice_mastered.wav" in run_files
    assert "${{ env.RUN_DIR || 'runs/manual-run' }}/references/" in run_files
    partly_built = (
        "storyboard.json",
        "edl.json",
        "cues.json",
        "shots.json",
        "shots/",
        "music.json",
    )
    audit = ("sfx.json", "approvals.jsonl")
    for name in (*partly_built, *audit):
        assert f"${{{{ env.RUN_DIR || 'runs/manual-run' }}}}/{name}" in run_files
    for path in run_files:
        assert path.startswith("${{ env.RUN_DIR || 'runs/manual-run' }}/")
    assert upload["with"]["name"] == "run-${{ env.RUN_ID || 'manual-run' }}"


def test_the_job_fails_only_at_the_end_so_artifacts_survive(workflow: dict) -> None:
    names = [step.get("name") for step in workflow["jobs"]["run"]["steps"]]

    assert names.index("Upload the run outputs") < names.index("Fail when the pipeline did not succeed")
    last = workflow["jobs"]["run"]["steps"][-1]
    assert last["name"] == "Fail when the pipeline did not succeed"
    assert last["if"] == "env.PIPELINE_EXIT != '0'"


def test_the_script_mode_reaches_the_container(workflow: dict) -> None:
    resolve = _step(workflow, "Resolve and check the inputs")
    run = _step(workflow, "Run the pipeline in the core image")

    assert 'INPUT_SCRIPT_MODE: ${{ inputs.script_mode }}' in yaml.safe_dump(resolve)
    assert "SCRIPT_MODE=$INPUT_SCRIPT_MODE" in resolve["run"]
    assert '--script-mode "$SCRIPT_MODE"' in run["run"]
    assert '[ -n "$SCRIPT_FILE" ] && args+=(--script-file "$SCRIPT_FILE")' in run["run"]


def test_the_resolve_step_refuses_file_mode_without_a_path(
    workflow: dict, tmp_path: pathlib.Path
) -> None:
    result = _resolve(
        workflow,
        tmp_path,
        account=ACCOUNTS[0],
        mode="live",
        duration="6",
        run_id="",
        script_mode="file",
        script_file="",
    )

    assert result.returncode == 1
    assert "script_mode=file needs a script_file path" in result.stdout + result.stderr


def test_the_resolve_step_exports_the_script_mode(
    workflow: dict, tmp_path: pathlib.Path
) -> None:
    result = _resolve(
        workflow,
        tmp_path,
        account=ACCOUNTS[1],
        mode="live",
        duration="6",
        run_id="",
        script_mode="file",
        script_file="config/scripts/psychology.json",
    )

    assert result.returncode == 0, result.stderr
    resolved = _resolved(tmp_path / "github_env")
    assert resolved["SCRIPT_MODE"] == "file"
    assert resolved["SCRIPT_FILE"] == "config/scripts/psychology.json"


def test_the_resolve_step_accepts_the_gemini_writer(
    workflow: dict, tmp_path: pathlib.Path
) -> None:
    result = _resolve(
        workflow,
        tmp_path,
        account=ACCOUNTS[0],
        mode="live",
        duration="6",
        run_id="",
        script_mode="gemini",
    )

    assert result.returncode == 0, result.stderr
    assert _resolved(tmp_path / "github_env")["SCRIPT_MODE"] == "gemini"


def test_the_resolve_step_refuses_an_unknown_writer(
    workflow: dict, tmp_path: pathlib.Path
) -> None:
    result = _resolve(
        workflow,
        tmp_path,
        account=ACCOUNTS[0],
        mode="live",
        duration="6",
        run_id="",
        script_mode="gpt",
    )

    assert result.returncode == 1
    assert "script_mode must be stub, gemini, ollama or file" in result.stdout + result.stderr
