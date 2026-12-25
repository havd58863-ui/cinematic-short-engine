"""Live reference images from Workers AI, exercised with a stub transport only."""

import base64
import json
import pathlib

import pytest

from engine.brain.transport import TransportError
from engine.config import load_references_config
from engine.contracts import AccountId, Storyboard, StoryboardShot
from engine.edit.render import run_media_command
from engine.qa.gates import probe_media
from engine.visuals.references import (
    CloudflareReferenceProvider,
    ReferenceError,
    ReferenceRequest,
    decode_image_response,
    ensure_references,
    reference_requests,
)

API = "https://api.cloudflare.com/client/v4"
MODEL = "@cf/black-forest-labs/flux-2-klein-4b"
SCHNELL = "@cf/black-forest-labs/flux-1-schnell"
ENV = {"CLOUDFLARE_ACCOUNT_ID": "acct-123", "CLOUDFLARE_API_TOKEN": "cf-token"}
PROMPT = "A quiet protagonist in soft window light, thin film grain."


def _png(tmp_path: pathlib.Path) -> bytes:
    path = tmp_path / "source.png"
    run_media_command(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "lavfi",
            "-i", "testsrc2=s=64x64:r=1", "-frames:v", "1", str(path),
        ]
    )
    return path.read_bytes()


def _request(tmp_path: pathlib.Path) -> ReferenceRequest:
    return ReferenceRequest(
        account=AccountId.PSYCHOLOGY,
        role="character",
        prompt=PROMPT,
        output_path=tmp_path / "references" / "character.png",
    )


def _provider(stub_transport, *, environ=None, model=None) -> CloudflareReferenceProvider:
    env = dict(ENV)
    env.update(environ or {})
    return CloudflareReferenceProvider(transport=stub_transport, environ=env, model=model)


def _multipart_fields(body: bytes, content_type: str) -> dict[str, str]:
    boundary = content_type.split("boundary=", 1)[1]
    fields: dict[str, str] = {}
    for part in body.split(b"--" + boundary.encode()):
        if b"Content-Disposition" not in part:
            continue
        head, _, value = part.partition(b"\r\n\r\n")
        name = head.split(b'name="', 1)[1].split(b'"', 1)[0].decode()
        fields[name] = value.rstrip(b"\r\n").decode()
    return fields


def _base64_image(tmp_path: pathlib.Path) -> dict:
    return {"result": {"image": base64.b64encode(_png(tmp_path)).decode("ascii")}, "success": True}


def test_the_default_model_is_the_klein_4b() -> None:
    provider = _provider(object())

    assert provider.model == MODEL
    assert provider.config["default_model"] == MODEL
    assert set(provider.config["models"]) == {
        MODEL,
        "@cf/black-forest-labs/flux-2-klein-9b",
        SCHNELL,
    }
    assert provider.config["models"][SCHNELL]["steps"] == 4
    assert provider.config["models"][SCHNELL]["transport"] == "json"
    assert provider.config["models"][MODEL]["transport"] == "multipart"
    assert provider.config["models"][MODEL]["steps"] is None
    assert provider.config["models"][MODEL]["width"] == 1024
    assert provider.config["models"][MODEL]["height"] == 1024
    assert load_references_config()["cloudflare"]["account_env"] == "CLOUDFLARE_ACCOUNT_ID"


def test_a_missing_account_id_is_refused_before_any_call(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([])
    provider = _provider(stub, environ={"CLOUDFLARE_ACCOUNT_ID": ""})

    with pytest.raises(ReferenceError, match="CLOUDFLARE_ACCOUNT_ID"):
        provider.create(_request(tmp_path))
    assert stub.calls == []


def test_a_missing_token_is_refused_before_any_call(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([])
    provider = _provider(stub, environ={"CLOUDFLARE_API_TOKEN": ""})

    with pytest.raises(ReferenceError, match="CLOUDFLARE_API_TOKEN"):
        provider.create(_request(tmp_path))
    assert stub.calls == []


def test_the_request_pins_the_account_model_and_prompt(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([_base64_image(tmp_path)])
    provider = _provider(stub)
    request = _request(tmp_path)

    image = provider.create(request)

    call = stub.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == f"{API}/accounts/acct-123/ai/run/{MODEL}"
    assert call["headers"]["Authorization"] == "Bearer cf-token"

    content_type = call["headers"]["Content-Type"]
    assert content_type.startswith("multipart/form-data; boundary=")
    assert isinstance(call["payload"], bytes)
    fields = _multipart_fields(call["payload"], content_type)
    assert fields == {"prompt": PROMPT, "width": "1024", "height": "1024"}

    assert image.provider == "cloudflare"
    assert (image.width, image.height) == (1080, 1920)
    probe = probe_media(pathlib.Path(image.path))
    assert (probe.width, probe.height) == (1080, 1920)
    assert pathlib.Path(image.path).suffix == ".png"


def test_schnell_sends_steps_and_accepts_a_data_uri(stub_transport, tmp_path: pathlib.Path) -> None:
    encoded = base64.b64encode(_png(tmp_path)).decode("ascii")
    stub = stub_transport([{"result": {"image": f"data:image/png;base64,{encoded}"}, "success": True}])
    provider = _provider(stub, model=SCHNELL)

    image = provider.create(_request(tmp_path))

    call = stub.calls[0]
    assert call["payload"] == {"prompt": PROMPT, "steps": 4}
    assert "Content-Type" not in call["headers"]
    assert pathlib.Path(image.path).is_file()


def test_klein_never_sends_steps_in_the_multipart_body(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([_base64_image(tmp_path)])
    provider = _provider(stub)

    provider.create(_request(tmp_path))

    call = stub.calls[0]
    fields = _multipart_fields(call["payload"], call["headers"]["Content-Type"])
    assert "steps" not in fields


def test_the_multipart_body_closes_with_the_boundary(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([_base64_image(tmp_path)])
    provider = _provider(stub)

    provider.create(_request(tmp_path))

    call = stub.calls[0]
    boundary = call["headers"]["Content-Type"].split("boundary=", 1)[1]
    assert call["payload"].endswith(f"--{boundary}--\r\n".encode())


def test_raw_image_bytes_are_accepted(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([_png(tmp_path)])
    provider = _provider(stub)

    image = provider.create(_request(tmp_path))

    assert pathlib.Path(image.path).is_file()
    assert (image.width, image.height) == (1080, 1920)


def test_an_images_list_is_accepted() -> None:
    payload = {"result": {"images": [base64.b64encode(b"\x89PNG\r\n\x1a\nimage").decode()]}}

    decoded = decode_image_response(json.dumps(payload).encode(), model=MODEL)
    assert decoded == b"\x89PNG\r\n\x1a\nimage"


def test_api_errors_are_named(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport(
        [
            {
                "success": False,
                "errors": [{"code": 5006, "message": "Account is over its limit"}],
                "messages": [],
                "result": None,
            }
        ]
    )
    provider = _provider(stub)

    with pytest.raises(ReferenceError, match="5006: Account is over its limit"):
        provider.create(_request(tmp_path))


def test_an_exhausted_quota_is_reported_as_quota(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport(
        [TransportError("POST ... failed: HTTP 429 Too Many Requests: quota exceeded", status=429)]
    )
    provider = _provider(stub)

    with pytest.raises(ReferenceError, match="quota"):
        provider.create(_request(tmp_path))


def test_other_transport_failures_are_wrapped(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([TransportError("POST ... failed: HTTP 400 Bad Request: bad prompt", status=400)])
    provider = _provider(stub)

    with pytest.raises(ReferenceError, match="reference call .* failed"):
        provider.create(_request(tmp_path))


def test_a_reply_that_is_neither_image_nor_json_is_refused() -> None:
    with pytest.raises(ReferenceError, match="neither an image nor JSON"):
        decode_image_response(b"<html>gateway error</html>", model=MODEL)


def test_a_klein_request_without_dimensions_sends_the_prompt_only(
    stub_transport, tmp_path: pathlib.Path, monkeypatch
) -> None:
    provider = _provider(stub_transport([_base64_image(tmp_path)]))
    monkeypatch.setitem(provider._config["models"][MODEL], "width", None)
    monkeypatch.setitem(provider._config["models"][MODEL], "height", None)

    provider.create(_request(tmp_path))

    call = provider._transport.calls[0]
    fields = _multipart_fields(call["payload"], call["headers"]["Content-Type"])
    assert fields == {"prompt": PROMPT}


def test_a_model_outside_the_config_is_refused(stub_transport) -> None:
    with pytest.raises(ReferenceError, match="model list"):
        _provider(stub_transport([]), model="@cf/black-forest-labs/flux-9-ultra")


def test_existing_references_are_reused_without_a_call(stub_transport, tmp_path: pathlib.Path) -> None:
    stub = stub_transport([_base64_image(tmp_path)] * 3)
    provider = _provider(stub)
    storyboard = Storyboard(
        account=AccountId.PSYCHOLOGY,
        shots=[
            StoryboardShot(
                index=0,
                name="shot_01_hook",
                prompt="A phone glowing face-up in an empty room at night.",
                duration_seconds=2.0,
            )
        ],
    )

    first = ensure_references(storyboard, output_dir=tmp_path, provider=provider)
    calls_after_first = len(stub.calls)
    second = ensure_references(storyboard, output_dir=tmp_path, provider=provider)

    assert len(first) == len(reference_requests(storyboard, output_dir=tmp_path)) == 2
    assert calls_after_first == 2
    assert len(stub.calls) == calls_after_first
    assert [image.path for image in first] == [image.path for image in second]
    assert all(image.provider == "cloudflare" for image in first)


def test_live_mode_uses_cloudflare_and_local_keeps_the_stub() -> None:
    from engine.orchestrator import PipelineRequest, build_references_provider
    from engine.visuals.references import StubReferenceProvider

    offline = PipelineRequest(output_dir=pathlib.Path("/tmp/offline"))
    live = offline.model_copy(update={"offline": False})

    assert isinstance(build_references_provider(offline), StubReferenceProvider)
    assert isinstance(build_references_provider(live), CloudflareReferenceProvider)
