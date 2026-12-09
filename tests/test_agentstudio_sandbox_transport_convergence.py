# -*- coding: utf-8 -*-
"""Sandbox rides the SDK 2.0 transport without changing its semantics."""

import httpx
import pytest

from dashscope.applications.agentstudio.sandbox.exceptions import (
    SandboxAPIError,
)
from dashscope.applications.agentstudio.sandbox.transport import (
    AsyncTransport,
    Transport,
)
from dashscope.errors import DashScopeError

BASE = "https://gw.test"
PATH = "/api/v1/agentstudio/files"


def _counting_pool(status=500):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            status,
            json={"error": {"code": "boom", "message": "m"}},
        )

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_retryable_status_is_never_retried(method):
    pool, calls = _counting_pool(500)
    with pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        with pytest.raises(SandboxAPIError):
            transport.request(method, PATH)
        transport.close()
    assert len(calls) == 1


def test_pool_default_workspace_headers_are_stripped():
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200, json={})

    with httpx.Client(
        headers={
            "X-DashScope-WorkSpace": "ws-pool",
            "X-DashScope-Workspace-Id": "ws-id-pool",
        },
        transport=httpx.MockTransport(handler),
    ) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        transport.request("GET", PATH)
        transport.close()
    assert "x-dashscope-workspace" not in seen
    assert "x-dashscope-workspace-id" not in seen
    assert seen["authorization"] == "Bearer platform-key"


def test_module_tag_stays_unmarked():
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        transport.request("GET", PATH)
        transport.close()
    assert seen["x-dashscope-sdk-client"].endswith("/agentstudio")


def test_http_error_translation_redacts_api_key():
    def handler(request):
        return httpx.Response(
            500,
            json={"error": {"code": "boom", "message": "leak platform-key"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        with pytest.raises(SandboxAPIError) as error:
            transport.request("POST", PATH)
        transport.close()
    assert "platform-key" not in str(error.value)
    assert "<redacted>" in str(error.value)
    assert error.value.code == "boom"
    # An explicit server status means the outcome is known;
    # outcome_unknown applies only to transport failures.
    assert error.value.outcome_unknown is False


async def test_async_retryable_status_is_never_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            500,
            json={"error": {"code": "boom", "message": "m"}},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        transport = AsyncTransport(BASE, "platform-key", http_client=pool)
        with pytest.raises(SandboxAPIError):
            await transport.request("POST", PATH)
        await transport.aclose()
    assert len(calls) == 1


class _CountingStream(httpx.SyncByteStream):
    """32MB error body that records how many bytes were actually read."""

    def __init__(self):
        self.read_bytes = 0

    def __iter__(self):
        chunk = b"x" * (1024 * 1024)
        for _ in range(32):
            self.read_bytes += len(chunk)
            yield chunk


class _AsyncCountingStream(httpx.AsyncByteStream):
    """Async twin of :class:`_CountingStream`."""

    def __init__(self):
        self.read_bytes = 0

    async def __aiter__(self):
        chunk = b"x" * (1024 * 1024)
        for _ in range(32):
            self.read_bytes += len(chunk)
            yield chunk


def test_oversized_error_body_is_capped():
    stream = _CountingStream()

    def handler(request):
        return httpx.Response(500, stream=stream)

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        with pytest.raises(SandboxAPIError) as error:
            transport.request("POST", PATH, json={})
        transport.close()
    assert error.value.code == "INVALID_RESPONSE"
    assert "too large" in str(error.value)
    # Error bodies obey the 8MB cap too; never buffer the full 32MB.
    assert stream.read_bytes < 32 * 1024 * 1024


async def test_async_oversized_error_body_is_capped():
    stream = _AsyncCountingStream()

    def handler(request):
        return httpx.Response(500, stream=stream)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        transport = AsyncTransport(BASE, "platform-key", http_client=pool)
        with pytest.raises(SandboxAPIError) as error:
            await transport.request("POST", PATH, json={})
        await transport.aclose()
    assert error.value.code == "INVALID_RESPONSE"
    assert stream.read_bytes < 32 * 1024 * 1024


def test_injected_pool_redirects_never_replay_post():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if "evil" in str(request.url):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(
            302,
            headers={"Location": "https://evil.test/redirected"},
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        with pytest.raises(SandboxAPIError):
            transport.request("POST", PATH, json={})
        transport.close()
    # Non-idempotent POSTs are never replayed through redirects; 3xx counts as failure.
    assert calls == [BASE + PATH]


def test_injected_pool_auth_never_overrides_bearer():
    seen = {}

    def handler(request):
        seen["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={})

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        auth=httpx.BasicAuth("u", "p"),
    ) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        transport.request("GET", PATH)
        transport.close()
    assert seen["authorization"] == "Bearer platform-key"


async def test_async_injected_pool_auth_never_overrides_bearer():
    seen = {}

    def handler(request):
        seen["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        auth=httpx.BasicAuth("u", "p"),
    ) as pool:
        transport = AsyncTransport(BASE, "platform-key", http_client=pool)
        await transport.request("GET", PATH)
        await transport.aclose()
    assert seen["authorization"] == "Bearer platform-key"


def test_core_log_reuses_caller_request_id(caplog):
    wire = {}

    def handler(request):
        wire["id"] = request.headers.get("x-dashscope-client-request-id")
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        with caplog.at_level("DEBUG", logger="dashscope"):
            transport.request("GET", PATH)
        transport.close()
    # The client_request_id in core logs must match the one actually on the wire.
    assert wire["id"]
    assert any(wire["id"] in message for message in caplog.messages)


def test_translate_fallback_redacts_api_key():
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200)),
    ) as pool:
        transport = Transport(BASE, "platform-key", http_client=pool)
        error = transport._translate(
            DashScopeError("leak platform-key"),
            "POST",
            "rid-1",
        )
        transport.close()
    assert "platform-key" not in str(error)
    assert "<redacted>" in str(error)


@pytest.mark.parametrize("mode", ["static", "record", "replay"])
@pytest.mark.parametrize("use_async", [False, True])
async def test_signed_upload_mock_is_offline(
    mode,
    use_async,
    tmp_path,
    monkeypatch,
):
    from dashscope.applications.agentstudio.sandbox import (
        AsyncSandboxClient,
        SandboxClient,
        UploadRequest,
        UploadTicket,
    )

    fixture = tmp_path / "capture.jsonl"
    monkeypatch.setenv("DASHSCOPE_DEV_MOCK", mode)
    monkeypatch.setenv("DASHSCOPE_DEV_MOCK_FIXTURE", str(fixture))
    request = UploadRequest(filename="example.txt")
    ticket = UploadTicket(
        id="file",
        upload_url="https://storage.test/file?sig=dummy",
    )
    source = tmp_path / "example.txt"
    source.write_bytes(b"example")

    def no_network(req):
        pytest.fail(f"Mock signed-upload workflow attempted a {req.method}")

    backend = httpx.MockTransport(no_network)
    if use_async:
        async with httpx.AsyncClient(transport=backend) as pool:
            async with AsyncSandboxClient(
                base_url=BASE,
                api_key="test",
                http_client=pool,
            ) as client:
                with pytest.raises(SandboxAPIError, match="DevKit mock mode"):
                    await client.template_files.prepare_upload(request)
                with pytest.raises(SandboxAPIError, match="DevKit mock mode"):
                    await client.template_files.upload_content(ticket, source)
    else:
        with httpx.Client(transport=backend) as pool:
            with SandboxClient(
                base_url=BASE,
                api_key="test",
                http_client=pool,
            ) as client:
                with pytest.raises(SandboxAPIError, match="DevKit mock mode"):
                    client.template_files.prepare_upload(request)
                with pytest.raises(SandboxAPIError, match="DevKit mock mode"):
                    client.template_files.upload_content(ticket, source)
    assert not fixture.exists()
