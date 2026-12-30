"""Reactor economy mode: cheapest model, one pinned session, always closed."""

import base64
import json
import pathlib
import sys

import pytest

from engine.brain.transport import TransportError
from engine.contracts import AccountId
from engine.edit.render import run_media_command
from engine.qa.gates import probe_media
from engine.visuals.shots import (
    FrameFit,
    ReactorProvider,
    SdkCaptureRunner,
    ShotError,
    ShotRequest,
)

API = "https://api.reactor.inc"
PROMPT = "A phone glowing face-up in an empty room at night."


def _request(
    tmp_path: pathlib.Path, *, references=(), seconds: float = 2.0, account=AccountId.PSYCHOLOGY
) -> ShotRequest:
    return ShotRequest(
        account=account,
        shot_id="shot_01",
        prompt=PROMPT,
        duration_seconds=seconds,
        output_path=tmp_path / "shot.mp4",
        references=list(references),
    )


class FakeCapture:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[dict] = []
        self._fail = fail

    def capture(
        self,
        *,
        session_id: str,
        jwt: str,
        model: str,
        prompt: str,
        prompt_command: str,
        start_command: str,
        references,
        seconds: float,
        output: pathlib.Path,
        max_session_seconds: float,
    ) -> None:
        self.calls.append(
            {
                "session_id": session_id,
                "jwt": jwt,
                "model": model,
                "prompt_command": prompt_command,
                "start_command": start_command,
                "prompt": prompt,
                "references": list(references),
                "seconds": seconds,
                "max_session_seconds": max_session_seconds,
            }
        )
        if self._fail:
            raise ShotError("the capture exploded")
        output.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s=1080x1920:r=30:d={seconds:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(output),
            ]
        )


def _provider(stub_transport, capture=None, environ=None, **kwargs) -> ReactorProvider:
    env = {"REACTOR_API_KEY": "rk_env_only"}
    env.update(environ or {})
    return ReactorProvider(
        transport=stub_transport,
        capture=capture or FakeCapture(),
        environ=env,
        **kwargs,
    )


def _happy_responses() -> list:
    return [{"jwt": "jwt-1", "expires_at": 1_700_000_000}, {"session_id": "sess-1"}, {}]


def test_the_default_model_is_on_the_cheapest_tier(stub_transport) -> None:
    provider = _provider(stub_transport([]))

    assert provider.model == "reactor/longlive-v2"
    costs = {entry["cost_per_minute_usd"] for entry in provider.config["models"].values()}
    assert costs == {0.102}
    assert provider.estimate_usd(provider.model, 6.0) == pytest.approx(0.0102)


def test_reference_shots_switch_to_the_image_model(stub_transport, tmp_path: pathlib.Path) -> None:
    reference = tmp_path / "character.png"
    reference.write_bytes(b"fake png")
    provider = _provider(stub_transport(_happy_responses()))
    capture = provider._capture

    assert provider.model_for(_request(tmp_path)) == "reactor/longlive-v2"
    assert provider.model_for(_request(tmp_path, references=[reference])) == "reactor/helios"

    result = provider.generate(_request(tmp_path, references=[reference]))

    assert result.model == "reactor/helios"
    assert capture.calls[0]["model"] == "reactor/helios"
    assert capture.calls[0]["prompt_command"] == "set_prompt"
    assert capture.calls[0]["references"] == [reference]
    assert result.references == [str(reference)]


def test_a_model_outside_the_economy_list_is_refused(stub_transport) -> None:
    with pytest.raises(ShotError, match="economy list"):
        ReactorProvider(
            transport=stub_transport([]),
            environ={"REACTOR_API_KEY": "rk_env_only"},
            model="reactor/fast-h3-omni",
        )


def test_the_token_pins_one_session_and_a_duration_cap(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport(_happy_responses())
    provider = _provider(stub)

    provider.generate(_request(tmp_path))

    tokens = stub.calls[0]
    assert tokens["method"] == "POST"
    assert tokens["url"] == f"{API}/tokens"
    assert tokens["headers"]["Reactor-API-Key"] == "rk_env_only"
    assert tokens["headers"]["Reactor-API-Version"] == "1"
    detail = tokens["payload"]["authorization_details"][0]
    assert tokens["payload"]["expires_after"] == 600
    assert detail["resources"] == {"models": {"match": ["reactor/longlive-v2"]}}
    assert detail["constraints"] == {"max_sessions": 1, "max_session_duration_seconds": 90}


def test_the_session_is_created_and_ended_immediately(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport(_happy_responses())
    provider = _provider(stub)

    result = provider.generate(_request(tmp_path))

    session = stub.calls[1]
    assert session["method"] == "POST"
    assert session["url"] == f"{API}/sessions"
    assert session["payload"] == {"model": {"name": "reactor/longlive-v2"}}
    assert session["headers"]["Authorization"] == "Bearer jwt-1"

    closed = stub.calls[2]
    assert closed["method"] == "DELETE"
    assert closed["url"] == f"{API}/sessions/sess-1"
    assert closed["payload"] == {"reason": "cinematic-short-engine shot complete"}
    assert result.check.ok, result.check.issues
    assert result.estimated_usd == pytest.approx(0.0034)
    capture = provider._capture
    assert capture.calls[0]["jwt"] == "jwt-1"
    assert capture.calls[0]["max_session_seconds"] == 90


def test_the_session_is_ended_even_when_the_capture_fails(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport(_happy_responses())
    provider = _provider(stub, capture=FakeCapture(fail=True))

    with pytest.raises(ShotError, match="capture exploded"):
        provider.generate(_request(tmp_path))

    assert stub.calls[-1]["method"] == "DELETE"
    assert stub.calls[-1]["url"] == f"{API}/sessions/sess-1"


def test_ending_the_session_retries_without_the_reason(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport(
        [
            {"jwt": "jwt-1"},
            {"session_id": "sess-1"},
            TransportError("400 reason rejected"),
            {},
        ]
    )
    provider = _provider(stub)

    provider.generate(_request(tmp_path))

    deletes = [call for call in stub.calls if call["method"] == "DELETE"]
    assert len(deletes) == 2
    assert deletes[0]["payload"] == {"reason": "cinematic-short-engine shot complete"}
    assert deletes[1]["payload"] is None


def test_a_session_the_sdk_already_closed_counts_as_ended(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport(
        [
            {"jwt": "jwt-1"},
            {"session_id": "sess-1"},
            TransportError(
                "DELETE https://api.reactor.inc/sessions/sess-1 failed: HTTP Error 404: Not Found"
            ),
        ]
    )
    provider = _provider(stub)

    result = provider.generate(_request(tmp_path))

    assert result.check.ok, result.check.issues
    assert [call["method"] for call in stub.calls].count("DELETE") == 1


def test_an_unendable_session_is_reported(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport(
        [
            {"jwt": "jwt-1"},
            {"session_id": "sess-1"},
            TransportError("first delete failed"),
            TransportError("second delete failed"),
        ]
    )
    provider = _provider(stub)

    with pytest.raises(ShotError, match="could not be ended"):
        provider.generate(_request(tmp_path))


def test_the_budget_guard_refuses_before_any_call(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([])
    provider = _provider(stub)
    provider._config["budget"]["max_usd_per_shot"] = 0.001

    with pytest.raises(ShotError, match="per-shot ceiling"):
        provider.generate(_request(tmp_path, seconds=2.0))
    assert stub.calls == []


def test_a_missing_key_is_refused_before_any_call(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([])
    provider = ReactorProvider(transport=stub, capture=FakeCapture(), environ={})

    with pytest.raises(ShotError, match="REACTOR_API_KEY"):
        provider.generate(_request(tmp_path))
    assert stub.calls == []


def test_the_base_url_can_be_overridden_from_the_environment(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport(_happy_responses())
    provider = _provider(stub, environ={"REACTOR_BASE_URL": "https://reactor.test/v1/"})

    provider.generate(_request(tmp_path))

    assert stub.calls[0]["url"] == "https://reactor.test/v1/tokens"
    assert stub.calls[1]["url"] == "https://reactor.test/v1/sessions"


class FakeFrame:
    def __init__(self, payload: bytes, shape: tuple[int, int, int]) -> None:
        self._payload = payload
        self.shape = shape

    def tobytes(self) -> bytes:
        return self._payload


class FakeTrack:
    def __init__(self) -> None:
        self.handlers = []

    def on_frame(self, func):
        self.handlers.append(func)
        return func


class FakeTrackList(list):
    def with_kind(self, kind):
        return self

    def with_direction(self, direction):
        return self

    def one(self):
        return self[0]


class FakeReactor:
    last: "FakeReactor | None" = None

    def __init__(
        self,
        *,
        model_name: str,
        jwt: str | None = None,
        api_key: str | None = None,
        max_session_duration_seconds: int | None = None,
        **_kwargs,
    ) -> None:
        FakeReactor.last = self
        self.model_name = model_name
        self.jwt = jwt
        self.max_session_duration_seconds = max_session_duration_seconds
        self.commands: list[tuple[str, dict]] = []
        self.status = "connecting"
        self.connected_session: str | None = None
        self.closed = False
        self.track = FakeTrack()
        self.tracks = FakeTrackList([self.track])

    async def __aenter__(self) -> "FakeReactor":
        return self

    async def __aexit__(self, *_exc) -> bool:
        self.closed = True
        return False

    async def connect(self, *, session_id: str | None = None) -> None:
        self.connected_session = session_id
        self.status = "ready"

    async def send_command(self, command: str, data: dict):
        self.commands.append((command, data))
        if command == "start":
            pixel = bytes([30, 120, 200]) * (48 * 28)
            for _ in range(6):
                for handler in self.track.handlers:
                    handler(FakeFrame(pixel, (28, 48, 3)))


def test_the_sdk_runner_adopts_the_session_and_encodes_frames(tmp_path: pathlib.Path) -> None:
    reference = tmp_path / "character.png"
    reference.write_bytes(b"png-bytes")
    output = tmp_path / "shot.mp4"
    runner = SdkCaptureRunner(reactor_class=FakeReactor, fps=30, grace_seconds=5.0)

    runner.capture(
        session_id="sess-1",
        jwt="jwt-1",
        model="reactor/helios",
        prompt=PROMPT,
        prompt_command="set_prompt",
        start_command="start",
        references=[reference],
        seconds=0.2,
        output=output,
        max_session_seconds=90,
    )

    reactor = FakeReactor.last
    assert reactor is not None
    assert reactor.model_name == "reactor/helios"
    assert reactor.jwt == "jwt-1"
    assert reactor.max_session_duration_seconds == 90
    assert reactor.connected_session == "sess-1"
    assert [command for command, _ in reactor.commands] == ["set_image", "set_prompt", "start"]
    assert base64.b64decode(reactor.commands[0][1]["image_b64"]) == b"png-bytes"
    assert reactor.commands[1][1] == {"prompt": PROMPT}
    assert reactor.closed is True
    probe = probe_media(output)
    assert (probe.width, probe.height) == (48, 28)


def test_the_sdk_runner_creates_the_shot_directory_it_writes_into(
    tmp_path: pathlib.Path,
) -> None:
    output = tmp_path / "run" / "shots" / "shot_01_hook.mp4"
    runner = SdkCaptureRunner(reactor_class=FakeReactor, fps=30, grace_seconds=5.0)

    runner.capture(
        session_id="sess-1",
        jwt="jwt-1",
        model="reactor/helios",
        prompt=PROMPT,
        prompt_command="set_prompt",
        start_command="start",
        references=[],
        seconds=0.2,
        output=output,
        max_session_seconds=90,
    )

    assert output.is_file()
    assert (probe_media(output).width, probe_media(output).height) == (48, 28)


def test_the_sdk_runner_names_the_missing_dependency(monkeypatch, tmp_path: pathlib.Path) -> None:
    monkeypatch.setitem(sys.modules, "reactor_sdk", None)

    with pytest.raises(ShotError, match="reactor-sdk is not installed"):
        SdkCaptureRunner().capture(
            session_id="sess-1",
            jwt="jwt-1",
            model="reactor/longlive-v2",
            prompt=PROMPT,
            prompt_command="set_shot",
            start_command="start",
            references=[],
            seconds=1.0,
            output=tmp_path / "shot.mp4",
            max_session_seconds=90,
        )


def test_the_run_ceiling_counts_every_shot_already_paid_for(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    provider = _provider(stub_transport([*_happy_responses(), {}]))
    provider._config["budget"]["max_usd_per_run"] = 0.02

    first = provider.generate(_request(tmp_path, seconds=6.0))
    assert first.estimated_usd == pytest.approx(0.0102)
    assert provider.spent_usd == pytest.approx(0.0102)

    with pytest.raises(ShotError, match="max_usd_per_run"):
        provider.generate(_request(tmp_path, seconds=6.0))

    assert provider.spent_usd == pytest.approx(0.0102)


def test_two_reference_images_send_one_and_name_the_skipped_one(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    character = tmp_path / "character.png"
    scene = tmp_path / "scene.png"
    for path in (character, scene):
        path.write_bytes(b"fake png")
    provider = _provider(stub_transport(_happy_responses()))

    result = provider.generate(_request(tmp_path, references=[character, scene]))

    assert result.references == [str(character)]
    assert result.skipped_references == [str(scene)]
    assert "scene.png" in result.warnings[0]
    assert provider._capture.calls[0]["references"] == [character]


def test_only_the_image_model_names_a_reference_limit(stub_transport, tmp_path: pathlib.Path) -> None:
    provider = _provider(stub_transport([]))
    economy = provider.config["models"]

    assert economy["reactor/longlive-v2"]["max_references"] == 0
    assert economy["reactor/helios"]["max_references"] == 1
    assert provider.model_for(_request(tmp_path)) == "reactor/longlive-v2"


def _quota_refusal(*, retry_after: float | None = 7) -> TransportError:
    body = {
        "error": "quota_exceeded",
        "message": "GPU minutes for this billing period are used up",
        "reason": "monthly_quota",
        "quota_type": "gpu_minutes",
        "limit": 60,
        "current": 60,
    }
    return TransportError(
        f"POST {API}/sessions failed: HTTP 429 Too Many Requests: {json.dumps(body)}",
        status=429,
        body=json.dumps(body),
        retry_after=retry_after,
    )


def test_a_rate_limited_token_stops_before_a_session_is_created(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([TransportError("429 too many requests")])
    provider = _provider(stub)

    with pytest.raises(ShotError, match="429"):
        provider.generate(_request(tmp_path))

    assert [call["url"] for call in stub.calls] == [f"{API}/tokens"]
    assert provider.spent_usd == 0.0


def test_a_rate_limited_session_reports_the_body_and_retry_after(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    sleeps: list[float] = []
    stub = stub_transport([_happy_responses()[0], _quota_refusal(), _quota_refusal(), _quota_refusal()])
    provider = _provider(stub, sleep=sleeps.append)

    with pytest.raises(ShotError) as caught:
        provider.generate(_request(tmp_path))

    message = str(caught.value)
    for expected in (
        "429",
        "error=quota_exceeded",
        "GPU minutes for this billing period are used up",
        "reason=monthly_quota",
        "quota_type=gpu_minutes",
        "limit=60",
        "current=60",
        "Retry-After 7s",
        "all 3 session attempts",
    ):
        assert expected in message
    assert sleeps == [7.0, 7.0]
    assert [call["url"] for call in stub.calls] == [f"{API}/tokens"] + [f"{API}/sessions"] * 3
    assert provider.spent_usd == 0.0


def test_a_rate_limited_session_succeeds_on_the_second_attempt(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    sleeps: list[float] = []
    token, _, _ = _happy_responses()
    stub = stub_transport([token, _quota_refusal(retry_after=3), {"session_id": "sess-1"}, {}])
    provider = _provider(stub, sleep=sleeps.append)

    result = provider.generate(_request(tmp_path))

    assert result.model == "reactor/longlive-v2"
    assert sleeps == [3.0]
    assert [call["url"] for call in stub.calls] == [
        f"{API}/tokens",
        f"{API}/sessions",
        f"{API}/sessions",
        f"{API}/sessions/sess-1",
    ]
    assert provider.spent_usd == pytest.approx(0.0034)


def test_the_retry_after_wait_is_capped_at_a_minute(stub_transport, tmp_path: pathlib.Path) -> None:
    sleeps: list[float] = []
    token, _, _ = _happy_responses()
    stub = stub_transport([token, _quota_refusal(retry_after=900), {"session_id": "sess-1"}, {}])
    provider = _provider(stub, sleep=sleeps.append)

    provider.generate(_request(tmp_path))

    assert sleeps == [60.0]


def test_a_429_without_retry_after_grows_a_bounded_backoff(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    sleeps: list[float] = []
    token, _, _ = _happy_responses()
    stub = stub_transport([token, *[_quota_refusal(retry_after=None) for _ in range(3)]])
    provider = _provider(stub, sleep=sleeps.append)

    with pytest.raises(ShotError, match="no Retry-After header"):
        provider.generate(_request(tmp_path))

    assert sleeps == [2.0, 4.0]


def test_a_payment_refusal_stops_the_run_at_once(stub_transport, tmp_path: pathlib.Path) -> None:
    sleeps: list[float] = []
    stub = stub_transport(
        [
            TransportError(
                "402 payment required",
                status=402,
                body='{"message": "balance is empty", "reason": "insufficient_funds"}',
            )
        ]
    )
    provider = _provider(stub, sleep=sleeps.append)

    with pytest.raises(ShotError) as caught:
        provider.generate(_request(tmp_path))

    message = str(caught.value)
    assert "402" in message and "balance is empty" in message
    assert len(stub.calls) == 1
    assert sleeps == []


def test_a_credential_refusal_stops_without_a_retry(stub_transport, tmp_path: pathlib.Path) -> None:
    sleeps: list[float] = []
    stub = stub_transport(
        [TransportError("401 Unauthorized", status=401, body='{"message": "key revoked"}')]
    )
    provider = _provider(stub, sleep=sleeps.append)

    with pytest.raises(ShotError) as caught:
        provider.generate(_request(tmp_path))

    message = str(caught.value)
    assert "401" in message and "credentials" in message and "key revoked" in message
    assert len(stub.calls) == 1
    assert sleeps == []


CAPACITY_BODY = '{"error": {"message": "no available capacity on this model"}}'


def _capacity_failure() -> TransportError:
    return TransportError(
        f"POST {API}/sessions failed: HTTP 429: {CAPACITY_BODY}",
        status=429,
        body=CAPACITY_BODY,
        retry_after=0,
    )


def test_a_capacity_refusal_steps_down_to_the_no_reference_model(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    reference = tmp_path / "character.png"
    reference.write_bytes(b"fake png")
    stub = stub_transport(
        [
            {"jwt": "jwt-1"},
            _capacity_failure(),
            _capacity_failure(),
            _capacity_failure(),
            {"jwt": "jwt-2"},
            {"session_id": "sess-2"},
            {},
        ]
    )
    provider = _provider(stub, sleep=lambda _seconds: None)

    result = provider.generate(_request(tmp_path, references=[reference]))

    assert result.model == "reactor/longlive-v2"
    assert result.fallback_reason is not None
    assert "no available capacity" in result.fallback_reason
    assert "reactor/longlive-v2" in result.fallback_reason
    assert result.skipped_references == [str(reference)]
    assert result.references == []
    assert result.estimated_usd == pytest.approx(0.0034)
    assert result.check.ok, result.check.issues
    assert provider._capture.calls[-1]["model"] == "reactor/longlive-v2"
    assert provider._capture.calls[-1]["references"] == []
    # Three capacity attempts on helios, then one session on the fallback model.
    assert [call["url"] for call in stub.calls].count(f"{API}/sessions") == 4


def test_payment_required_stops_without_any_model_switch(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport(
        [
            {"jwt": "jwt-1"},
            TransportError(
                f"POST {API}/sessions failed: HTTP 402: payment required",
                status=402,
                body='{"error": "payment required"}',
            ),
        ]
    )
    provider = _provider(stub, sleep=lambda _seconds: None)

    with pytest.raises(ShotError, match="402"):
        provider.generate(_request(tmp_path, references=[tmp_path / "character.png"]))

    assert [call["url"] for call in stub.calls].count(f"{API}/sessions") == 1


def test_an_exhausted_quota_never_switches_models(stub_transport, tmp_path: pathlib.Path) -> None:
    body = '{"error": "quota exceeded for this account"}'
    stub = stub_transport(
        [
            {"jwt": "jwt-1"},
            TransportError(
                f"POST {API}/sessions failed: HTTP 429: {body}",
                status=429,
                body=body,
                retry_after=0,
            ),
            TransportError(
                f"POST {API}/sessions failed: HTTP 429: {body}",
                status=429,
                body=body,
                retry_after=0,
            ),
            TransportError(
                f"POST {API}/sessions failed: HTTP 429: {body}",
                status=429,
                body=body,
                retry_after=0,
            ),
        ]
    )
    provider = _provider(stub, sleep=lambda _seconds: None)

    with pytest.raises(ShotError, match="429"):
        provider.generate(_request(tmp_path, references=[tmp_path / "character.png"]))

    assert [call["url"] for call in stub.calls].count(f"{API}/sessions") == 3


def test_a_storytelling_shot_stops_instead_of_losing_its_references(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    reference = tmp_path / "character.png"
    reference.write_bytes(b"fake png")
    stub = stub_transport(
        [{"jwt": "jwt-1"}, _capacity_failure(), _capacity_failure(), _capacity_failure()]
    )
    provider = _provider(stub, sleep=lambda _seconds: None)

    with pytest.raises(ShotError, match="reference images"):
        provider.generate(
            _request(tmp_path, references=[reference], account=AccountId.STORYTELLING)
        )

    # Three capacity attempts on the reference model, then stop: never the no-reference one.
    session_calls = [call for call in stub.calls if call["url"] == f"{API}/sessions"]
    assert len(session_calls) == 3
    assert {call["payload"]["model"]["name"] for call in session_calls} == {"reactor/helios"}


def test_the_fallback_never_costs_more_than_the_approved_rate(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    stub = stub_transport([{"jwt": "jwt-1"}, _capacity_failure(), _capacity_failure(), _capacity_failure()])
    provider = _provider(stub, sleep=lambda _seconds: None)
    provider._config["models"]["reactor/longlive-v2"]["cost_per_minute_usd"] = 0.4

    with pytest.raises(ShotError, match="pricier model"):
        provider.generate(_request(tmp_path, references=[tmp_path / "character.png"]))

    assert [call["url"] for call in stub.calls].count(f"{API}/sessions") == 3


def test_every_model_in_the_policy_costs_the_same_approved_rate(stub_transport) -> None:
    config = _provider(stub_transport([])).config

    assert config["capacity_fallback"] == {
        "from": "reactor/helios",
        "to": "reactor/longlive-v2",
        "phrases": ["no available capacity", "no capacity available"],
        "locked_accounts": [AccountId.STORYTELLING.value],
        "max_cost_per_minute_usd": 0.102,
    }
    assert {entry["cost_per_minute_usd"] for entry in config["models"].values()} == {0.102}


class _RefittingCapture(FakeCapture):
    """A capture whose session resized its own track mid-shot, as live #15 did."""

    def capture(self, **kwargs) -> FrameFit:
        super().capture(**kwargs)
        return FrameFit(
            frames=180,
            frames_resized=54,
            from_sizes=["1280x704"],
            to_size="1280x720",
        )


def test_a_mid_shot_frame_resize_is_a_warning_not_a_failed_shot(
    stub_transport, tmp_path: pathlib.Path
) -> None:
    provider = _provider(stub_transport(_happy_responses()), capture=_RefittingCapture())

    result = provider.generate(_request(tmp_path))

    assert result.fit is not None
    assert result.fit.frames_resized == 54
    assert result.fit.from_sizes == ["1280x704"]
    assert result.fit.to_size == "1280x720"
    assert any("resized 54 of 180 frames" in warning for warning in result.warnings)


def test_a_steady_session_records_no_refit(stub_transport, tmp_path: pathlib.Path) -> None:
    provider = _provider(stub_transport(_happy_responses()))

    result = provider.generate(_request(tmp_path))

    assert result.fit is None
    assert result.warnings == []


def test_the_sdk_runner_returns_the_frame_fit(tmp_path: pathlib.Path) -> None:
    runner = SdkCaptureRunner(reactor_class=FakeReactor, fps=30, grace_seconds=5.0)

    fit = runner.capture(
        session_id="sess-1",
        jwt="jwt-1",
        model="reactor/helios",
        prompt=PROMPT,
        prompt_command="set_prompt",
        start_command="start",
        references=[],
        seconds=0.2,
        output=tmp_path / "steady.mp4",
        max_session_seconds=90,
    )

    assert fit is not None
    assert fit.frames_resized == 0
    assert fit.to_size == "48x28"
