# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Hardening coverage for Sandbox validation, transport, facets and Web UI.

Complements test_agentstudio_sandbox.py (public contracts and recipes) with
the boundary behaviors: input validation, error mapping, polling timeouts,
SSE framing, upload limits and preview resource ownership. No cloud needed.
"""

import base64
import io
import json
import struct
import subprocess
import threading
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from dashscope import Client
from dashscope.agentstudio.sandbox import (
    AsyncEventSubscription,
    AsyncSandboxClient,
    Compute,
    EventSubscription,
    FileMount,
    LaunchRequest,
    ModelConfig,
    OfficialImage,
    SandboxAPIError,
    SandboxConnection,
    SandboxCreateRequest,
    SandboxInfo,
    SandboxWaitTimeoutError,
    SandboxWebUi,
    TemplateCreateRequest,
    TemplateInfo,
    TemplateUpdateRequest,
    TurnResult,
    UploadRequest,
    UploadedFile,
    UploadTicket,
    WebUiOptions,
)
from dashscope.applications.agentstudio.sandbox import _bootstrap
from dashscope.applications.agentstudio.sandbox import _validation as v
from dashscope.applications.agentstudio.sandbox import web_ui as web_ui_module
from dashscope.applications.agentstudio.sandbox.client import SandboxClient
from dashscope.applications.agentstudio.sandbox.streaming import _EventDecoder
from dashscope.applications.agentstudio.sandbox.transport import (
    Transport,
    resolve_base_url,
)

BASE = "https://sandbox.test/api/v1"
PREFIX = "/api/v1/agentstudio"
INSTANCE = {"sandboxID": "sbx-unit", "state": "running"}
CONNECTED = dict(
    INSTANCE,
    templateID="tpl-unit",
    domain="sbx.test",
    envdUrl="https://envd.sbx.test",
    envdAccessToken="envd-tok",
    trafficAccessToken="traffic-tok",
)


def _http(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


@contextmanager
def _client(handler):
    with _http(handler) as pool, Client(
        api_key="platform-key",
        base_url=BASE,
        http_client=pool,
    ) as client:
        yield client


@contextmanager
def _sandbox(handler, **kwargs):
    with _http(handler) as pool:
        client = SandboxClient(
            base_url=BASE,
            api_key="platform-key",
            http_client=pool,
            **kwargs,
        )
        try:
            yield client
        finally:
            client.close()


@contextmanager
def _transport(handler=None):
    transport = Transport(
        BASE,
        "platform-key",
        http_client=_http(handler) if handler is not None else None,
    )
    try:
        yield transport
    finally:
        transport.close()


def _router(routes, calls=None):
    def handle(request):
        key = (request.method, request.url.path.removeprefix(PREFIX))
        if calls is not None:
            calls.append(key)
        assert key in routes, key
        value = routes[key]
        if isinstance(value, httpx.Response):
            return value
        if request.url.path.startswith(PREFIX + "/agent-runtime/"):
            value = {"data": value}
        return (
            httpx.Response(204)
            if value is None
            else httpx.Response(200, json=value)
        )

    return handle


def _event(sequence, kind="message.delta", turn="ar-unit"):
    return {"turn_id": turn, "sequence": sequence, "type": kind}


def _sse(*events):
    return "".join("data: " + json.dumps(e) + "\n\n" for e in events)


def _sse_response(*events):
    return httpx.Response(
        200,
        text=_sse(*events),
        headers={"Content-Type": "text/event-stream"},
    )


# --- input validation ------------------------------------------------------


@pytest.mark.parametrize("value", [None, 1, "", "   "])
def test_required_rejects_blank_and_non_strings(value):
    with pytest.raises(ValueError):
        v.required(value, "field")


@pytest.mark.parametrize(
    "value",
    ["x" * 257, ".", "..", "a/b", "a\\b", "a?b", "a#b", "a%b", "a b", "a\x7f"],
)
def test_resource_id_rejects_path_and_control_characters(value):
    with pytest.raises(ValueError):
        v.resource_id(value)


def test_resource_id_quotes_for_url_use():
    assert v.resource_id("模板-1") == "%E6%A8%A1%E6%9D%BF-1"
    assert v.resource_id("a-b._~") == "a-b._~"


@pytest.mark.parametrize(
    "value",
    [True, 0, -1, float("inf"), float("nan"), "3"],
)
def test_positive_rejects_non_durations(value):
    with pytest.raises(ValueError):
        v.positive(value, "timeout")


def test_seconds_accepts_timedelta_and_enforces_bounds():
    assert v.seconds(timedelta(minutes=2), "timeout") == 120
    with pytest.raises(ValueError):
        v.seconds(1.5, "timeout")
    with pytest.raises(ValueError):
        v.seconds(299, "budget", minimum=300)
    with pytest.raises(ValueError):
        v.seconds(604801, "budget", maximum=604800)


def test_remaining_reports_last_status_on_timeout():
    with pytest.raises(SandboxWaitTimeoutError) as error:
        v.remaining(0.0, "tpl-unit", "BUILDING")
    assert error.value.resource_id == "tpl-unit"
    assert error.value.status == "BUILDING"
    assert isinstance(error.value, TimeoutError)


@pytest.mark.parametrize("value", [".", "..", "a/b", "a\\b", "a\nb", "a\x7f"])
def test_filename_rejects_path_components(value):
    with pytest.raises(ValueError):
        v.filename(value)


@pytest.mark.parametrize(
    "url",
    [
        "ftp://x.test",
        "https://user:pass@x.test",
        "https://x.test?query=1",
        "https://x.test#fragment",
        "https://x.test:0",
        "https://x.test:not-a-port",
        "https://x.test/a\nb",
        "https://",
    ],
)
def test_http_url_rejects_unsafe_urls(url):
    with pytest.raises(ValueError):
        v.http_url(url)


def test_http_url_normalizes_trailing_slash():
    assert v.http_url("https://x.test/base/") == "https://x.test/base"


class _RecordingStream(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.closed_calls = 0

    def close(self):
        self.closed_calls += 1
        super().close()


def test_bounded_stream_closes_content_on_success():
    stream = _RecordingStream(b"abc")
    assert b"".join(v.bounded_stream(stream, 10, 3)) == b"abc"
    assert stream.closed_calls == 1


@pytest.mark.parametrize(
    "data,limit,size",
    [
        (b"abcd", 3, -1),  # content exceeds the limit
        (b"abcd", 10, 3),  # content exceeds the declared size
        (b"ab", 10, 3),  # content shorter than the declared size
        (b"ab", 1, 3),  # declared size exceeds the limit
    ],
)
def test_bounded_stream_rejects_size_mismatch_and_closes(data, limit, size):
    stream = _RecordingStream(data)
    with pytest.raises(ValueError):
        list(v.bounded_stream(stream, limit, size))
    assert stream.closed_calls == 1


@pytest.mark.parametrize("size", [True, -2])
def test_bounded_stream_rejects_invalid_declared_size(size):
    stream = _RecordingStream(b"")
    with pytest.raises(ValueError):
        list(v.bounded_stream(stream, 10, size))
    assert stream.closed_calls == 1


def test_bounded_stream_rejects_text_content():
    stream = Mock()
    stream.read.return_value = "text"
    with pytest.raises(ValueError):
        list(v.bounded_stream(stream, 10))
    stream.close.assert_called_once()


# --- transport -------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://x.test/api/v1", "https://x.test"),
        ("https://x.test/api/v1/agentstudio", "https://x.test"),
        ("https://x.test/api/v1/agentstudio/agent-runtime", "https://x.test"),
        ("https://x.test/compatible-mode/v1", "https://x.test"),
        ("https://x.test/proxy/api/v1", "https://x.test/proxy"),
        ("https://x.test/custom/", "https://x.test/custom"),
    ],
)
def test_resolve_base_url_strips_known_suffixes_once(url, expected):
    assert resolve_base_url(url) == expected


@pytest.mark.parametrize("key", ["", "k" * 8193, "a,b", "a b", "中文", None])
def test_transport_rejects_invalid_api_keys(key):
    with pytest.raises(ValueError):
        Transport(BASE, key)


@pytest.mark.parametrize("path", ["relative", "//x.test/api"])
def test_transport_requires_absolute_api_path(path):
    with _transport() as transport:
        with pytest.raises(ValueError):
            transport.request("GET", path)


def test_transport_closed_client_rejects_requests_and_registration():
    transport = Transport(BASE, "platform-key")
    transport.close()
    with pytest.raises(ValueError):
        transport.request("GET", "/api/v1/agentstudio/files")
    with pytest.raises(ValueError):
        transport.register(object())


def test_transport_strips_workspace_headers_and_sets_request_id():
    seen = {}

    def handle(request):
        seen.update(request.headers)
        return httpx.Response(200, json={})

    with _transport(handle) as transport:
        transport.request(
            "GET",
            "/api/v1/agentstudio/files",
            headers={"X-DashScope-WorkSpace": "ws-1"},
        )
    assert "x-dashscope-workspace" not in seen
    assert seen["authorization"] == "Bearer platform-key"
    assert seen["x-dashscope-client-request-id"]


@pytest.mark.parametrize(
    "method,code,unknown",
    [
        ("GET", "REQUEST_TIMEOUT", False),
        ("POST", "OUTCOME_UNKNOWN", True),
    ],
)
def test_transport_timeout_maps_by_method_safety(method, code, unknown):
    def handle(request):
        raise httpx.ReadTimeout("slow", request=request)

    with _transport(handle) as transport:
        with pytest.raises(SandboxAPIError) as error:
            transport.request(method, "/api/v1/agentstudio/files")
    assert error.value.code == code
    assert error.value.outcome_unknown is unknown
    assert error.value.request_id


def test_transport_business_error_in_200_body_redacts_api_key():
    def handle(request):
        return httpx.Response(
            200,
            json={"code": "500", "message": "boom platform-key"},
        )

    with _transport(handle) as transport:
        with pytest.raises(SandboxAPIError) as error:
            transport.request("GET", "/api/v1/agentstudio/files")
    assert error.value.code == "500"
    assert "platform-key" not in str(error.value)
    assert "<redacted>" in str(error.value)


@pytest.mark.parametrize("code", ["200", "0", "OK", "SUCCESS"])
def test_transport_success_codes_pass_through(code):
    def handle(request):
        return httpx.Response(200, json={"code": code, "value": 1})

    with _transport(handle) as transport:
        data = transport.request("GET", "/api/v1/agentstudio/files")
    assert data["value"] == 1


def test_transport_agent_envelope_requires_data_object():
    def handle(request):
        return httpx.Response(200, json={"data": None})

    with _transport(handle) as transport:
        with pytest.raises(SandboxAPIError) as error:
            transport.request(
                "GET",
                "/api/v1/agentstudio/agent-runtime/instances",
                agent=True,
            )
    assert error.value.code == "INVALID_RESPONSE"


def test_transport_invalid_json_success_is_invalid_response():
    def handle(request):
        return httpx.Response(200, text="not json")

    with _transport(handle) as transport:
        with pytest.raises(SandboxAPIError) as error:
            transport.request("GET", "/api/v1/agentstudio/files")
    assert error.value.code == "INVALID_RESPONSE"


def test_transport_oversized_response_is_rejected():
    def handle(request):
        return httpx.Response(200, content=b"x" * (8 * 1024 * 1024 + 1))

    with _transport(handle) as transport:
        with pytest.raises(SandboxAPIError) as error:
            transport.request("GET", "/api/v1/agentstudio/files")
    assert error.value.code == "INVALID_RESPONSE"


def test_put_signed_strips_credential_headers_and_keeps_query(tmp_path):
    source = tmp_path / "data.bin"
    source.write_bytes(b"payload")
    seen = {}

    def handle(request):
        seen.update(request.headers)
        assert request.url.path == "/obj"
        assert request.url.params["sig"] == "1"
        assert request.content == b"payload"
        return httpx.Response(200)

    with _transport(handle) as transport:
        transport.put_signed(
            "https://oss.test/obj?sig=1",
            source,
            headers={
                "Authorization": "Bearer platform-key",
                "Cookie": "session=1",
                "X-DashScope-WorkSpace": "ws-1",
                "X-Custom": "keep",
            },
        )
    assert "authorization" not in seen
    assert "cookie" not in seen
    assert "x-dashscope-workspace" not in seen
    assert seen["x-custom"] == "keep"


@pytest.mark.parametrize(
    "url",
    ["ftp://oss.test/obj", "https://user:pass@oss.test/obj", "https://"],
)
def test_put_signed_rejects_unsafe_urls(url, tmp_path):
    source = tmp_path / "data.bin"
    source.write_bytes(b"")
    with _transport() as transport:
        with pytest.raises(ValueError):
            transport.put_signed(url, source)


def test_put_signed_failure_and_unknown_outcome(tmp_path):
    source = tmp_path / "data.bin"
    source.write_bytes(b"")

    def failed(request):
        return httpx.Response(403)

    with _transport(failed) as transport:
        with pytest.raises(SandboxAPIError) as error:
            transport.put_signed("https://oss.test/obj", source)
    assert error.value.code == "SIGNED_UPLOAD_FAILED"

    def broken(request):
        raise httpx.ConnectError("reset", request=request)

    with _transport(broken) as transport:
        with pytest.raises(SandboxAPIError) as error:
            transport.put_signed("https://oss.test/obj", source)
    assert error.value.code == "OUTCOME_UNKNOWN"
    assert error.value.outcome_unknown


def test_transport_close_closes_subscriptions_and_keeps_first_error():
    transport = Transport(BASE, "platform-key")
    first = Mock()
    first.close.side_effect = RuntimeError("first")
    second = Mock()
    transport.register(first)
    transport.register(second)
    with pytest.raises(RuntimeError, match="first"):
        transport.close()
    first.close.assert_called_once()
    second.close.assert_called_once()
    assert transport._client.is_closed  # pylint: disable=protected-access
    transport.close()  # idempotent


# --- templates -------------------------------------------------------------


def test_template_create_rejects_inconsistent_image_resolution():
    def handle(request):
        return httpx.Response(
            200,
            json={
                "imageName": "other-image",
                "imageUrl": "https://registry.test/x",
            },
        )

    with _sandbox(handle) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.templates.create(
                TemplateCreateRequest(
                    name="test",
                    image=OfficialImage.CODE_INTERPRETER,
                    cpu_count=1,
                    memory_mb=2048,
                ),
            )
    assert error.value.code == "INVALID_RESPONSE"


def test_template_create_rejects_exact_url_mismatch():
    def handle(request):
        assert request.url.params["imageUrl"] == "https://registry.test/pinned"
        return httpx.Response(
            200,
            json={
                "imageName": "code-interpreter-v1",
                "imageUrl": "https://registry.test/different",
            },
        )

    with _sandbox(handle) as sandbox:
        with pytest.raises(SandboxAPIError):
            sandbox.templates.create(
                TemplateCreateRequest(
                    name="test",
                    image=OfficialImage.CODE_INTERPRETER,
                    from_image="https://registry.test/pinned",
                    cpu_count=1,
                    memory_mb=2048,
                ),
            )


def test_template_list_requires_array_and_sends_paging_params():
    seen = {}

    def handle(request):
        seen.update(request.url.params)
        return httpx.Response(200, json=[{"templateID": "tpl-unit"}])

    with _sandbox(handle) as sandbox:
        items = sandbox.templates.list(limit=7, page_no=2)
    assert isinstance(items[0], TemplateInfo)
    assert seen == {"limit": "7", "pageNo": "2"}

    with _sandbox(lambda r: httpx.Response(200, json={})) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.templates.list()
    assert error.value.code == "INVALID_RESPONSE"


def test_wait_ready_polls_until_ready():
    statuses = iter(["BUILDING", "BUILDING", "READY"])

    def handle(request):
        return httpx.Response(200, json={"status": next(statuses)})

    with _sandbox(handle, poll_interval=0.01) as sandbox:
        status = sandbox.templates.wait_ready("tpl-unit", "b1", timeout=5)
    assert status.ready


@pytest.mark.parametrize(
    "failed",
    ["ERROR", "FAILED", "CANCELLED", "CANCELED"],
)
def test_wait_ready_raises_on_failed_build(failed):
    def handle(request):
        return httpx.Response(200, json={"status": failed})

    with _sandbox(handle) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.templates.wait_ready("tpl-unit", "b1", timeout=5)
    assert error.value.code == "TEMPLATE_BUILD_FAILED"
    assert error.value.body["status"] == failed


def test_wait_ready_deadline_reports_last_status():
    def handle(request):
        return httpx.Response(200, json={"status": "BUILDING"})

    with _sandbox(handle, poll_interval=0.01) as sandbox:
        with pytest.raises(SandboxWaitTimeoutError) as error:
            sandbox.templates.wait_ready("tpl-unit", "b1", timeout=0.05)
    assert error.value.resource_id == "tpl-unit"
    assert error.value.status == "BUILDING"


def test_wait_ready_converts_request_timeout_within_budget():
    def handle(request):
        raise httpx.ReadTimeout("slow", request=request)

    with _sandbox(handle) as sandbox:
        with pytest.raises(SandboxWaitTimeoutError):
            sandbox.templates.wait_ready("tpl-unit", "b1", timeout=5)


def test_template_update_and_delete_use_expected_verbs():
    calls = []
    routes = {
        ("PUT", "/sandbox/templates/tpl-unit"): {"templateID": "tpl-unit"},
        ("DELETE", "/sandbox/templates/tpl-unit"): None,
    }
    with _sandbox(_router(routes, calls)) as sandbox:
        sandbox.templates.update(
            "tpl-unit",
            TemplateUpdateRequest(description="updated"),
        )
        sandbox.templates.delete("tpl-unit")
    assert calls == [
        ("PUT", "/sandbox/templates/tpl-unit"),
        ("DELETE", "/sandbox/templates/tpl-unit"),
    ]


def test_template_info_defaults_from_first_build_and_names():
    info = TemplateInfo.from_dict(
        {
            "templateCode": "tpl-unit",
            "names": ["display-name"],
            "builds": [{"buildID": "b1", "status": "READY"}],
            "envConfig": None,
            "mntConfig": None,
        },
    )
    assert info.id == "tpl-unit"
    assert info.name == "display-name"
    assert info.build_id == "b1"
    assert info.build_status == "READY"
    assert info.env_config == {} and info.mounts == []


# --- sandboxes -------------------------------------------------------------


def test_sandbox_list_maps_filters_and_requires_array():
    seen = {}

    def handle(request):
        seen.update(request.url.params)
        return httpx.Response(200, json=[INSTANCE])

    with _sandbox(handle) as sandbox:
        items = sandbox.sandboxes.list(
            template_id="tpl-unit",
            sandbox_id="sbx-unit",
            state="running",
            limit=7,
        )
    assert isinstance(items[0], SandboxInfo)
    assert seen == {
        "limit": "7",
        "templateID": "tpl-unit",
        "sandboxID": "sbx-unit",
        "state": "running",
    }

    with _sandbox(lambda r: httpx.Response(200, json={})) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.sandboxes.list()
    assert error.value.code == "INVALID_RESPONSE"


def test_sandbox_handle_pause_resume_refresh_connection():
    calls = []
    routes = {
        ("POST", "/sandbox/sandboxes"): INSTANCE,
        ("POST", "/sandbox/sandboxes/sbx-unit/pause"): None,
        ("POST", "/sandbox/sandboxes/sbx-unit/resume"): CONNECTED,
        ("GET", "/sandbox/sandboxes/sbx-unit"): CONNECTED,
        ("DELETE", "/sandbox/sandboxes/sbx-unit"): None,
    }
    with _sandbox(_router(routes, calls)) as sandbox:
        handle = sandbox.sandboxes.create(
            SandboxCreateRequest(template_id="tpl-unit"),
        )
        assert repr(handle) == "SandboxHandle(id='sbx-unit')"
        assert handle.connection.domain is None
        handle.pause()
        assert handle.resume() is handle
        assert handle.connection.domain == "sbx.test"
        assert handle.get().connection.envd_access_token == "envd-tok"
        handle.release()
    assert calls[-1] == ("DELETE", "/sandbox/sandboxes/sbx-unit")


def test_sandbox_connection_repr_hides_credentials():
    info = SandboxInfo.from_dict(CONNECTED)
    text = repr(info)
    assert "envd-tok" not in text and "traffic-tok" not in text


# --- template files --------------------------------------------------------


def test_template_file_upload_missing_file_is_io_error(tmp_path):
    with _sandbox(lambda r: httpx.Response(200, json={})) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.template_files.upload(tmp_path / "absent.txt")
    assert error.value.code == "FILE_IO_ERROR"


def test_signed_upload_ticket_flow(tmp_path):
    source = tmp_path / "data.bin"
    source.write_bytes(b"payload")
    calls = []
    routes = {
        ("POST", "/files"): {
            "id": "file-unit",
            "status": "pending",
            "upload_url": "https://oss.test/obj?sig=1",
        },
        ("POST", "/files/file-unit/complete"): {
            "id": "file-unit",
            "status": "available",
        },
    }

    def handle(request):
        if request.method == "PUT":
            assert request.url.host == "oss.test"
            assert request.content == b"payload"
            assert "authorization" not in request.headers
            calls.append(("PUT", "/obj"))
            return httpx.Response(200)
        if request.url.path == PREFIX + "/files":
            body = json.loads(request.content)
            assert body["source"] == "sandbox_template"
            assert body["filename"] == "data.bin"
        return _router(routes, calls)(request)

    with _sandbox(handle) as sandbox:
        ticket = sandbox.template_files.prepare_upload(
            UploadRequest(filename="data.bin", size_bytes=7),
        )
        sandbox.template_files.upload_content(ticket, source)
        file = sandbox.template_files.complete("file-unit")
    assert file.status == "available"
    assert ("PUT", "/obj") in calls


def test_wait_available_rejects_failed_file_status():
    def handle(request):
        return httpx.Response(
            200,
            json={"id": "file-unit", "status": "rejected"},
        )

    with _sandbox(handle) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.template_files.wait_available("file-unit", timeout=5)
    assert error.value.code == "FILE_REJECTED"


def test_wait_available_polls_then_returns_available():
    statuses = iter(["pending", "available"])

    def handle(request):
        return httpx.Response(
            200,
            json={"id": "file-unit", "status": next(statuses)},
        )

    with _sandbox(handle, poll_interval=0.01) as sandbox:
        file = sandbox.template_files.wait_available("file-unit", timeout=5)
    assert file.status == "available"


def test_download_replaces_atomically_and_keeps_original_on_failure(tmp_path):
    target = tmp_path / "out.bin"
    target.write_bytes(b"original")

    def ok(request):
        assert request.url.path == PREFIX + "/files/file-unit/content"
        return httpx.Response(200, content=b"downloaded")

    with _sandbox(ok) as sandbox:
        assert sandbox.template_files.download("file-unit", target) == target
    assert target.read_bytes() == b"downloaded"

    def failed(request):
        return httpx.Response(500, json={"error": {"message": "boom"}})

    with _sandbox(failed) as sandbox:
        with pytest.raises(SandboxAPIError):
            sandbox.template_files.download("file-unit", target)
    assert target.read_bytes() == b"downloaded"
    assert list(tmp_path.glob("*.part")) == []


# --- harness agents --------------------------------------------------------

LAUNCH_ROUTES = {
    ("POST", "/agent-runtime/instances"): {
        "instance_id": "ai-unit",
        "operation_id": "op-start",
    },
    ("GET", "/agent-runtime/operations/op-start"): {
        "operation_id": "op-start",
        "status": "SUCCEEDED",
    },
    ("GET", "/agent-runtime/instances/ai-unit"): {
        "instance_id": "ai-unit",
        "state": "READY",
        "default_session_id": "as-unit",
    },
}


def _launch_request():
    return LaunchRequest(image=OfficialImage.DEEPSEEK_HARNESS)


def test_launch_waits_for_operation_then_connects():
    with _sandbox(_router(LAUNCH_ROUTES)) as sandbox:
        handle = sandbox.agents.launch(_launch_request(), timeout=5)
    assert handle.id == "ai-unit"
    assert handle.default_session.id == "as-unit"


@pytest.mark.parametrize(
    "status,code,unknown",
    [
        ("FAILED", "QUOTA_EXCEEDED", False),
        ("UNKNOWN", "OPERATION_UNKNOWN", True),
    ],
)
def test_launch_operation_failure_carries_code_and_status(
    status,
    code,
    unknown,
):
    routes = dict(LAUNCH_ROUTES)
    routes[("GET", "/agent-runtime/operations/op-start")] = {
        "operation_id": "op-start",
        "status": status,
        "error": {"code": "QUOTA_EXCEEDED"} if status == "FAILED" else None,
    }
    with _sandbox(_router(routes)) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.agents.launch(_launch_request(), timeout=5)
    assert error.value.code == code
    assert error.value.outcome_unknown is unknown
    assert error.value.resource_id == "op-start"
    assert error.value.status == status


def test_connect_requires_ready_state_and_default_session():
    routes = dict(LAUNCH_ROUTES)
    routes[("GET", "/agent-runtime/instances/ai-unit")] = {
        "instance_id": "ai-unit",
        "state": "STARTING",
    }
    with _sandbox(_router(routes)) as sandbox:
        with pytest.raises(SandboxAPIError) as error:
            sandbox.agents.connect("ai-unit")
    assert error.value.code == "INSTANCE_NOT_READY"

    routes[("GET", "/agent-runtime/instances/ai-unit")] = {
        "instance_id": "ai-unit",
        "state": "READY",
    }
    with _sandbox(_router(routes)) as sandbox:
        with pytest.raises(ValueError):
            sandbox.agents.connect("ai-unit")


@pytest.mark.parametrize("limit", [0, 101, True, "5"])
def test_agent_paging_rejects_invalid_limit(limit):
    with _sandbox(_router({})) as sandbox:
        with pytest.raises(ValueError):
            sandbox.agents.list_instances(limit=limit)


def test_list_sessions_and_turns_forward_cursor():
    seen = []
    routes = {
        ("GET", "/agent-runtime/instances/ai-unit/sessions"): {
            "items": [{"session_id": "as-unit"}],
            "next_cursor": "c2",
        },
        ("GET", "/agent-runtime/sessions/as-unit/turns"): {
            "items": [{"turn_id": "ar-unit", "status": "SUCCEEDED"}],
        },
    }

    def handle(request):
        seen.append(dict(request.url.params))
        return _router(routes)(request)

    with _sandbox(handle) as sandbox:
        page = sandbox.agents.list_sessions("ai-unit", limit=3, cursor="c1")
        turns = sandbox.agents.session("as-unit").list_turns(limit=2)
    assert page.next_cursor == "c2"
    assert page.items[0].id == "as-unit"
    assert turns.items[0].id == "ar-unit"
    assert seen[0] == {"limit": "3", "cursor": "c1"}
    assert seen[1] == {"limit": "2"}


def test_turn_cancel_and_cancelled_is_terminal():
    routes = {
        ("POST", "/agent-runtime/turns/ar-unit/cancel"): {
            "turn_id": "ar-unit",
            "status": "CANCELLED",
        },
        ("GET", "/agent-runtime/turns/ar-unit"): {
            "turn_id": "ar-unit",
            "status": "CANCELLED",
        },
    }
    with _sandbox(_router(routes)) as sandbox:
        turn = sandbox.agents.turn("ar-unit")
        assert turn.cancel().status == "CANCELLED"
        assert turn.wait(timeout=5).status == "CANCELLED"


def _uploaded_file(file_id="f1", instance="ai-unit"):
    return UploadedFile(
        id=file_id,
        instance_id=instance,
        name="data.txt",
        path="/home/user/workspace/uploads/data.txt",
        size_bytes=3,
    )


@pytest.mark.parametrize(
    "files",
    [
        [_uploaded_file(), _uploaded_file()],  # duplicate
        [_uploaded_file(), _uploaded_file("f2", "ai-other")],  # cross-instance
        ["not-an-uploaded-file"],
        [_uploaded_file(f"f{i}") for i in range(17)],  # too many
    ],
)
def test_submit_with_files_rejects_invalid_references(files):
    with _sandbox(_router({})) as sandbox:
        with pytest.raises(ValueError):
            sandbox.agents.session("as-unit").submit_with_files("hi", files)


@pytest.mark.parametrize(
    "text,deadline_seconds",
    [
        ("", 120),
        ("x" * (1024 * 1024 + 1), 120),
        ("hi", 0),
        ("hi", 3601),
    ],
)
def test_submit_rejects_invalid_prompt_or_deadline(text, deadline_seconds):
    with _sandbox(_router({})) as sandbox:
        with pytest.raises(ValueError):
            sandbox.agents.session("as-unit").submit(text, deadline_seconds)


def test_submit_with_files_sends_attachment_ids():
    seen = {}

    def handle(request):
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"data": {"turn_id": "ar-unit"}},
        )

    with _sandbox(handle) as sandbox:
        turn = sandbox.agents.session("as-unit").submit_with_files(
            "分析附件",
            [_uploaded_file()],
            deadline_seconds=60,
        )
    assert turn.id == "ar-unit"
    assert seen["attachment_ids"] == ["f1"]
    assert seen["deadline_seconds"] == 60
    assert seen["input"] == [{"type": "text", "text": "分析附件"}]


def _upload_routes(response):
    routes = dict(LAUNCH_ROUTES)
    routes[("GET", "/agent-runtime/instances/ai-unit")] = dict(
        routes[("GET", "/agent-runtime/instances/ai-unit")],
        max_upload_bytes=1024,
    )
    routes[("POST", "/agent-runtime/instances/ai-unit/files")] = response
    return routes


def test_upload_streams_file_and_validates_response(tmp_path):
    source = tmp_path / "data.txt"
    source.write_bytes(b"abc")
    seen = {}

    def handle(request):
        if request.url.path.endswith("/files"):
            seen.update(request.headers)
            assert request.url.params["name"] == "data.txt"
            assert request.content == b"abc"
        return _router(
            _upload_routes(
                {
                    "file_id": "f1",
                    "instance_id": "ai-unit",
                    "name": "data.txt",
                    "path": "/home/user/workspace/uploads/data.txt",
                    "size_bytes": 3,
                },
            ),
        )(request)

    with _sandbox(handle) as sandbox:
        handle_ = sandbox.agents.connect("ai-unit")
        uploaded = handle_.upload(source)
    assert uploaded.id == "f1"
    assert seen["content-length"] == "3"
    assert seen["content-type"] == "application/octet-stream"


@pytest.mark.parametrize(
    "field,value",
    [("instance_id", "ai-other"), ("size_bytes", 99)],
)
def test_upload_rejects_mismatched_response(field, value, tmp_path):
    source = tmp_path / "data.txt"
    source.write_bytes(b"abc")
    response = {
        "file_id": "f1",
        "instance_id": "ai-unit",
        "name": "data.txt",
        "path": "/home/user/workspace/uploads/data.txt",
        "size_bytes": 3,
    }
    response[field] = value
    with _sandbox(_router(_upload_routes(response))) as sandbox:
        agent = sandbox.agents.connect("ai-unit")
        with pytest.raises(SandboxAPIError) as error:
            agent.upload(source)
    assert error.value.code == "INVALID_RESPONSE"


def test_upload_enforces_instance_limit_before_http(tmp_path):
    source = tmp_path / "data.txt"
    source.write_bytes(b"abcd")
    calls = []
    routes = dict(LAUNCH_ROUTES)
    routes[("GET", "/agent-runtime/instances/ai-unit")] = dict(
        routes[("GET", "/agent-runtime/instances/ai-unit")],
        max_upload_bytes=3,
    )
    with _sandbox(_router(routes, calls)) as sandbox:
        agent = sandbox.agents.connect("ai-unit")
        with pytest.raises(ValueError):
            agent.upload(source)
    assert not any(path.endswith("/files") for _, path in calls)


@pytest.mark.parametrize("size", [-2, 10])
def test_upload_stream_size_errors_close_the_stream(size):
    stream = _RecordingStream(b"abc")
    with _sandbox(_router(LAUNCH_ROUTES)) as sandbox:
        agent = sandbox.agents.connect("ai-unit")
        with pytest.raises(ValueError):
            agent.upload("data.txt", stream=stream, size_bytes=size)
    assert stream.closed_calls >= 1


def test_new_session_posts_to_instance_sessions():
    routes = dict(LAUNCH_ROUTES)
    routes[("POST", "/agent-runtime/instances/ai-unit/sessions")] = {
        "session_id": "as-2",
    }
    with _sandbox(_router(routes)) as sandbox:
        agent = sandbox.agents.connect("ai-unit")
        session = agent.new_session()
    assert session.id == "as-2"


# --- SSE streaming ---------------------------------------------------------


@pytest.mark.parametrize("sequence", [True, -1, 2**63, "1"])
def test_decoder_rejects_invalid_after_sequence(sequence):
    with pytest.raises(ValueError):
        _EventDecoder("ar-unit", sequence)


def _feed_event(decoder, event, event_id=None):
    if event_id is not None:
        decoder.feed("id: " + event_id)
    decoder.feed("data: " + json.dumps(event))
    return decoder.feed("")


@pytest.mark.parametrize(
    "event",
    [
        {"turn_id": "other", "sequence": 1, "type": "x"},
        {"turn_id": "ar-unit", "sequence": 2, "type": "x"},  # gap
        {"turn_id": "ar-unit", "sequence": 0, "type": "x"},
        {"turn_id": "ar-unit", "sequence": True, "type": "x"},
        {"turn_id": "ar-unit", "sequence": 1},  # missing type
        {"turn_id": "ar-unit", "sequence": 1, "type": ""},
        [],
    ],
)
def test_decoder_rejects_invalid_events(event):
    decoder = _EventDecoder("ar-unit", 0)
    with pytest.raises(SandboxAPIError) as error:
        _feed_event(decoder, event)
    assert error.value.code == "INVALID_RESPONSE"


def test_decoder_rejects_inconsistent_event_id():
    decoder = _EventDecoder("ar-unit", 0)
    with pytest.raises(SandboxAPIError):
        _feed_event(decoder, _event(1), event_id="ar-unit:9")


def test_decoder_skips_replayed_sequences_and_comments():
    decoder = _EventDecoder("ar-unit", 2)
    assert decoder.feed(": keep-alive") is None
    assert _feed_event(decoder, _event(2)) is None
    assert _feed_event(decoder, _event(3))["sequence"] == 3
    assert decoder.last_sequence == 3


def test_decoder_joins_multiline_data():
    decoder = _EventDecoder("ar-unit", 0)
    decoder.feed('data: {"turn_id": "ar-unit",')
    decoder.feed('data: "sequence": 1, "type": "x"}')
    event = decoder.feed("")
    assert event["sequence"] == 1


def test_decoder_rejects_invalid_json_and_oversized_event():
    decoder = _EventDecoder("ar-unit", 0)
    decoder.feed("data: {not json")
    with pytest.raises(SandboxAPIError):
        decoder.feed("")
    decoder = _EventDecoder("ar-unit", 0)
    with pytest.raises(SandboxAPIError):
        decoder.feed("data: " + "x" * (4 * 1024 * 1024))


def test_decoder_eof_requires_complete_event():
    decoder = _EventDecoder("ar-unit", 0)
    decoder.feed("data: {}")
    with pytest.raises(SandboxAPIError):
        decoder.eof()


TURN_PATH = "/api/v1/agentstudio/agent-runtime/turns/ar-unit"


def test_subscription_iteration_stops_at_terminal_event():
    events = [
        _event(1),
        _event(2, "turn.completed"),
        _event(3),
    ]
    with _transport(lambda r: _sse_response(*events)) as transport:
        sub = EventSubscription(transport, TURN_PATH, "ar-unit")
        assert list(sub) == events[:2]
        assert sub.last_sequence == 2
        # pylint: disable-next=protected-access
        assert not transport._subscriptions


def test_subscription_strips_bom_and_checks_content_type():
    body = "\ufeff" + _sse(_event(1, "turn.completed"))
    response = httpx.Response(
        200,
        text=body,
        headers={"Content-Type": "text/event-stream; charset=utf-8"},
    )
    with _transport(lambda r: response) as transport:
        sub = EventSubscription(transport, TURN_PATH, "ar-unit")
        assert [e["sequence"] for e in sub] == [1]

    with _transport(lambda r: httpx.Response(200, json={})) as transport:
        sub = EventSubscription(transport, TURN_PATH, "ar-unit")
        with pytest.raises(SandboxAPIError) as error:
            list(sub)
    assert error.value.code == "INVALID_RESPONSE"


def test_subscription_mode_guards():
    with _transport(lambda r: _sse_response()) as transport:
        sub = EventSubscription(transport, TURN_PATH, "ar-unit")
        with pytest.raises(ValueError):
            sub.wait()
        sub.close()
        callback_sub = EventSubscription(
            transport,
            TURN_PATH,
            "ar-unit",
            callback=lambda event: None,
        )
        with pytest.raises(ValueError):
            iter(callback_sub)
        callback_sub.wait(timeout=5)


def test_callback_failure_propagates_through_wait():
    def broken(event):
        raise RuntimeError("callback broke")

    with _transport(
        lambda r: _sse_response(_event(1, "turn.completed")),
    ) as transport:
        sub = EventSubscription(
            transport,
            TURN_PATH,
            "ar-unit",
            callback=broken,
        )
        with pytest.raises(RuntimeError, match="callback broke"):
            sub.wait(timeout=5)


def test_callback_wait_timeout_keeps_subscription_usable():
    started = threading.Event()
    release = threading.Event()

    def blocking(event):
        started.set()
        release.wait(5)

    with _transport(
        lambda r: _sse_response(_event(1, "turn.completed")),
    ) as transport:
        sub = EventSubscription(
            transport,
            TURN_PATH,
            "ar-unit",
            callback=blocking,
        )
        assert started.wait(5)
        with pytest.raises(SandboxWaitTimeoutError):
            sub.wait(timeout=0.05)
        release.set()
        sub.wait(timeout=5)
        sub.close()


@pytest.mark.asyncio
async def test_async_subscription_iterates_and_closes():
    from dashscope.applications.agentstudio.sandbox.transport import (
        AsyncTransport,
    )

    events = [_event(1), _event(2, "turn.completed")]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: _sse_response(*events)),
    ) as pool:
        transport = AsyncTransport(
            BASE,
            "platform-key",
            http_client=pool,
        )
        sub = AsyncEventSubscription(transport, TURN_PATH, "ar-unit")
        assert [event async for event in sub] == events
        assert sub.last_sequence == 2
        await transport.aclose()


@pytest.mark.asyncio
async def test_async_subscription_supports_awaitable_callback():
    from dashscope.applications.agentstudio.sandbox.transport import (
        AsyncTransport,
    )

    received = []

    async def callback(event):
        received.append(event)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: _sse_response(_event(1, "turn.completed")),
        ),
    ) as pool:
        transport = AsyncTransport(
            BASE,
            "platform-key",
            http_client=pool,
        )
        sub = AsyncEventSubscription(
            transport,
            TURN_PATH,
            "ar-unit",
            callback=callback,
        )
        await sub.wait(timeout=5)
        assert [e["sequence"] for e in received] == [1]
        with pytest.raises(ValueError):
            sub.__aiter__()
        await transport.aclose()


# --- Web UI option validation ----------------------------------------------


def test_validate_rejects_unsupported_image_and_options_type():
    with pytest.raises(ValueError):
        web_ui_module._validate("openclaw", WebUiOptions())
    with pytest.raises(ValueError):
        web_ui_module._validate(OfficialImage.BROWSER, WebUiOptions())
    with pytest.raises(TypeError):
        web_ui_module._validate(OfficialImage.OPENCLAW, {"sandbox_id": "s"})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sandbox_id": 5},
        {"auto_pair_openclaw": "yes"},
        {"image_url": "https://x.test/i", "sandbox_id": "sbx-unit"},
        {"image_url": "https://x.test/i", "ready_template_id": "tpl-unit"},
        {"sandbox_id": "sbx-unit", "model_base_url": "https://m.test"},
        {"sandbox_id": "bad/id"},
        {"ready_template_id": "bad id"},
        {"model_id": "-leading"},
        {"model_id": "x" * 129},
        {"model_id": "qwen"},
        {"model_api_key": "k"},
        {"model_base_url": "ftp://m.test"},
        {"model_base_url": "https://u:p@m.test"},
        {"model_base_url": "https://m.test?q=1"},
        {"openclaw_model_api": "openai-completions"},
    ],
)
def test_validate_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        web_ui_module._validate(
            OfficialImage.DEEPSEEK_HARNESS,
            WebUiOptions(**kwargs),
        )


def test_validate_normalizes_and_defaults_model():
    validated = web_ui_module._validate(
        OfficialImage.DEEPSEEK_HARNESS,
        WebUiOptions(model_base_url=" https://m.test ", model_api_key=" k "),
    )
    assert validated.model_base_url == "https://m.test"
    assert validated.model_id == "qwen3.7-plus"
    assert validated.model_api_key == "k"
    blank = web_ui_module._validate(
        OfficialImage.OPENCLAW,
        WebUiOptions(sandbox_id="  "),
    )
    assert blank.sandbox_id is None


def test_validate_accepts_openclaw_model_api():
    for api in ("openai-completions", "anthropic-messages"):
        validated = web_ui_module._validate(
            OfficialImage.OPENCLAW,
            WebUiOptions(
                model_base_url="https://m.test",
                openclaw_model_api=api,
            ),
        )
        assert validated.openclaw_model_api == api
    with pytest.raises(ValueError):
        web_ui_module._validate(
            OfficialImage.OPENCLAW,
            WebUiOptions(
                model_base_url="https://m.test",
                openclaw_model_api="other",
            ),
        )


def test_check_node_requires_system_ca_support(monkeypatch):
    monkeypatch.setattr(
        web_ui_module.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0),
    )
    web_ui_module._check_node()


@pytest.mark.parametrize(
    "failure",
    [
        SimpleNamespace(returncode=1),
        FileNotFoundError("node"),
        subprocess.TimeoutExpired("node", 5),
    ],
)
def test_check_node_maps_unavailable(monkeypatch, failure):
    def run(*args, **kwargs):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(web_ui_module.subprocess, "run", run)
    with pytest.raises(SandboxAPIError) as error:
        web_ui_module._check_node()
    assert error.value.code == "WEB_UI_NODE_UNAVAILABLE"


@pytest.mark.parametrize(
    "data,expected",
    [(b"abc\n", "abc"), (b"abc\r\n", "abc"), (b"", None)],
)
def test_read_line_accepts_bounded_ascii(data, expected):
    assert web_ui_module._read_line(io.BytesIO(data)) == expected


@pytest.mark.parametrize("data", [b"x" * 4097 + b"\n", b"abc", b"\xff\n"])
def test_read_line_rejects_invalid_responses(data):
    with pytest.raises(OSError):
        web_ui_module._read_line(io.BytesIO(data))


# --- Web UI resource ownership ----------------------------------------------


def test_resources_close_releases_owned_resources_once(tmp_path):
    resources = web_ui_module._Resources(Mock(), Mock())
    script = tmp_path / "preview.mjs"
    script.write_text("")
    resources.script = str(script)
    resources.sandbox = Mock()
    resources.owned_template = "tpl-unit"
    resources.preview = object()
    resources.owned_client = Mock()
    resources.parent_transport = Mock()
    resources.close()
    resources.sandbox.release.assert_called_once()
    resources.templates.delete.assert_called_once_with("tpl-unit")
    resources.transport.unregister.assert_called_once_with(resources.preview)
    resources.parent_transport.unregister.assert_called_once_with(
        resources.preview,
    )
    resources.owned_client.close.assert_called_once()
    assert not script.exists()
    resources.close()
    resources.sandbox.release.assert_called_once()


def test_resources_close_keeps_first_error_and_continues():
    resources = web_ui_module._Resources(Mock(), Mock())
    resources.sandbox = Mock()
    resources.sandbox.release.side_effect = RuntimeError("release failed")
    resources.owned_template = "tpl-unit"
    resources.templates.delete.side_effect = RuntimeError("delete failed")
    with pytest.raises(RuntimeError, match="release failed"):
        resources.close()
    resources.templates.delete.assert_called_once()


def test_resources_close_kills_running_proxy():
    resources = web_ui_module._Resources(Mock(), Mock())
    proxy = Mock()
    proxy.poll.return_value = None
    resources.proxy = proxy
    resources.close()
    proxy.kill.assert_called_once()
    proxy.wait.assert_called_once_with(timeout=5)
    proxy.stdin.close.assert_called_once()
    proxy.stdout.close.assert_called_once()


def test_resources_close_tolerates_missing_script(tmp_path):
    resources = web_ui_module._Resources(Mock(), Mock())
    resources.script = str(tmp_path / "gone.mjs")
    resources.close()


def test_web_ui_repr_redacts_url_and_context_manager_closes():
    resources = Mock()
    preview = SandboxWebUi(
        "http://127.0.0.1:1/__preview/tok",
        "sbx-unit",
        "tpl-unit",
        resources,
    )
    assert "tok" not in repr(preview)
    assert "<redacted>" in repr(preview)
    with preview as entered:
        assert entered is preview
    resources.close.assert_called_once()


@pytest.mark.asyncio
async def test_web_ui_async_context_manager_closes():
    resources = Mock()
    preview = SandboxWebUi(
        "http://127.0.0.1:1/__preview/t",
        "sbx-unit",
        "tpl-unit",
        resources,
    )
    async with preview as entered:
        assert entered is preview
    resources.close.assert_called_once()


def _preview_route(openclaw=False):
    return SimpleNamespace(
        upstream="https://8080-sbx-unit.sbx.test/",
        login_token="tok",
        headers={},
        openclaw=openclaw,
        bootstrap=None,
    )


def _patch_preview(monkeypatch, route, start_proxy):
    monkeypatch.setattr(web_ui_module, "_check_node", lambda: None)
    monkeypatch.setattr(_bootstrap, "prepare", lambda *a, **k: route)
    monkeypatch.setattr(web_ui_module._Resources, "start_proxy", start_proxy)


def test_open_web_ui_owns_created_sandbox(monkeypatch):
    seen = {}

    def start_proxy(self, route, auto_pair):
        seen["auto_pair"] = auto_pair
        return "http://127.0.0.1:4321/__preview/unit"

    _patch_preview(monkeypatch, _preview_route(), start_proxy)
    calls = []
    routes = {
        ("POST", "/sandbox/sandboxes"): INSTANCE,
        ("POST", "/sandbox/sandboxes/sbx-unit/connect"): CONNECTED,
        ("DELETE", "/sandbox/sandboxes/sbx-unit"): None,
    }
    with _sandbox(_router(routes, calls)) as client:
        preview = client.sandboxes.open_web_ui(
            OfficialImage.DEEPSEEK_HARNESS,
            WebUiOptions(ready_template_id="tpl-unit"),
        )
        assert preview.sandbox_id == "sbx-unit"
        assert preview.template_id == "tpl-unit"
        assert seen["auto_pair"] is False
        preview.close()
        preview.close()
    assert calls.count(("DELETE", "/sandbox/sandboxes/sbx-unit")) == 1


def test_open_web_ui_creates_and_owns_template(monkeypatch):
    _patch_preview(
        monkeypatch,
        _preview_route(),
        lambda self, route, auto_pair: "http://127.0.0.1:4321/__preview/u",
    )
    calls = []
    routes = {
        ("GET", "/agent-runtime/template-config"): {
            "images": [],
            "resource_configs": [{"cpu": 2, "memory_mib": 2048}],
            "default_compute": {"cpu": 2, "memory_mib": 2048},
        },
        ("GET", "/sandbox/images/deepseek-harness"): {
            "imageName": "deepseek-harness",
            "imageUrl": "https://images.test/dsh",
        },
        ("POST", "/sandbox/v3/templates"): {
            "templateID": "tpl-new",
            "buildID": "build-1",
        },
        ("GET", "/sandbox/templates/tpl-new/builds/build-1/status"): {
            "status": "READY",
        },
        ("POST", "/sandbox/sandboxes"): INSTANCE,
        ("POST", "/sandbox/sandboxes/sbx-unit/connect"): dict(
            CONNECTED,
            templateID="tpl-new",
        ),
        ("DELETE", "/sandbox/sandboxes/sbx-unit"): None,
        ("DELETE", "/sandbox/templates/tpl-new"): None,
    }
    with _sandbox(_router(routes, calls), poll_interval=0.01) as client:
        preview = client.sandboxes.open_web_ui(OfficialImage.DEEPSEEK_HARNESS)
        assert preview.template_id == "tpl-new"
        preview.close()
    assert ("DELETE", "/sandbox/sandboxes/sbx-unit") in calls
    assert ("DELETE", "/sandbox/templates/tpl-new") in calls


def test_open_web_ui_proxy_failure_releases_sandbox(monkeypatch):
    def start_proxy(self, route, auto_pair):
        raise OSError("node died")

    _patch_preview(monkeypatch, _preview_route(), start_proxy)
    calls = []
    routes = {
        ("POST", "/sandbox/sandboxes"): INSTANCE,
        ("POST", "/sandbox/sandboxes/sbx-unit/connect"): CONNECTED,
        ("DELETE", "/sandbox/sandboxes/sbx-unit"): None,
    }
    with _sandbox(_router(routes, calls)) as client:
        with pytest.raises(SandboxAPIError) as error:
            client.sandboxes.open_web_ui(
                OfficialImage.DEEPSEEK_HARNESS,
                WebUiOptions(ready_template_id="tpl-unit"),
            )
    assert error.value.code == "WEB_UI_UNAVAILABLE"
    assert ("DELETE", "/sandbox/sandboxes/sbx-unit") in calls


def test_open_web_ui_rejects_template_mismatch(monkeypatch):
    monkeypatch.setattr(web_ui_module, "_check_node", lambda: None)
    calls = []
    routes = {("POST", "/sandbox/sandboxes/sbx-unit/connect"): CONNECTED}
    with _sandbox(_router(routes, calls)) as client:
        with pytest.raises(ValueError):
            client.sandboxes.open_web_ui(
                OfficialImage.DEEPSEEK_HARNESS,
                WebUiOptions(
                    sandbox_id="sbx-unit",
                    ready_template_id="tpl-other",
                ),
            )
    assert calls == [("POST", "/sandbox/sandboxes/sbx-unit/connect")]


def test_open_web_ui_reuse_does_not_release_existing_sandbox(monkeypatch):
    seen = {}

    def start_proxy(self, route, auto_pair):
        seen["auto_pair"] = auto_pair
        return "http://127.0.0.1:4321/__preview/unit"

    _patch_preview(monkeypatch, _preview_route(openclaw=True), start_proxy)
    calls = []
    routes = {("POST", "/sandbox/sandboxes/sbx-unit/connect"): CONNECTED}
    with _sandbox(_router(routes, calls)) as client:
        preview = client.sandboxes.open_web_ui(
            OfficialImage.OPENCLAW,
            WebUiOptions(sandbox_id="sbx-unit", auto_pair_openclaw=False),
        )
        assert preview.template_id == "tpl-unit"
        assert seen["auto_pair"] is False
        preview.close()
    assert calls == [("POST", "/sandbox/sandboxes/sbx-unit/connect")]


def test_open_web_ui_rejects_closed_client():
    with _sandbox(_router({})) as client:
        client.close()
        with pytest.raises(ValueError):
            client.sandboxes.open_web_ui(OfficialImage.OPENCLAW)


# --- envd bootstrap ----------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "http://x.test",
        "https://u:p@x.test",
        "https://x.test?q=1",
        "https://x.test#f",
        "https://x.test/a\nb",
        "ftp://x.test",
        "https://",
    ],
)
def test_endpoint_rejects_unsafe_urls(value):
    with pytest.raises(OSError):
        _bootstrap._endpoint(value)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("https://x.test", "https://x.test/"),
        ("https://x.test/", "https://x.test/"),
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080/"),
    ],
)
def test_endpoint_accepts_https_and_loopback(value, expected):
    assert _bootstrap._endpoint(value) == expected


def _frame(value, flags=0):
    data = json.dumps(value).encode()
    return bytes([flags]) + struct.pack(">I", len(data)) + data


def _process_stream(text="ok\n", exit_code=0):
    return (
        _frame({"event": {"start": {"pid": 7}}})
        + _frame(
            {
                "event": {
                    "data": {
                        "stdout": base64.b64encode(text.encode()).decode(),
                    },
                },
            },
        )
        + _frame({"event": {"end": {"exited": True, "exitCode": exit_code}}})
        + _frame({}, flags=2)
    )


def test_stdout_decodes_complete_process_stream():
    assert _bootstrap._stdout(_process_stream("hello\n")) == "hello\n"


def test_stdout_ignores_output_before_start():
    early = _frame(
        {"event": {"data": {"stdout": base64.b64encode(b"early").decode()}}},
    )
    assert _bootstrap._stdout(early + _process_stream("late")) == "late"


@pytest.mark.parametrize(
    "response",
    [
        b"",
        b"\x00\x00",
        _frame({"event": {"start": {"pid": 7}}}),
        _frame({"event": {"start": {"pid": 0}}})
        + _frame({"event": {"end": {"exited": True}}})
        + _frame({}, 2),
        _frame({"event": {"end": {"exited": True}}}) + _frame({}, 2),
        _process_stream(exit_code=1),
        _process_stream() + _frame({"event": {"data": {}}}),
        _frame({"event": {"start": {"pid": 7}}}) + _frame({}, 2),
        _frame({"event": {"start": {"pid": 7}}})
        + _frame({"event": {"end": {"exited": True}}})
        + _frame({"error": {"code": "x"}}, 2),
        _frame({"event": {"start": {"pid": 7}}})
        + _frame({"event": {"end": {"exited": True}}})
        + _frame({"event": {"data": {}}})
        + _frame({}, 2),
        _frame([1, 2]),
        bytes([1]) + struct.pack(">I", 2) + b"{}",
        _frame({"event": {"start": {"pid": 7}}})
        + _frame({"event": {"data": {"stdout": "!!!"}}})
        + _frame({"event": {"end": {"exited": True}}})
        + _frame({}, 2),
        _frame({"event": {"start": {"pid": 7}}})
        + _frame({"event": {"end": {"exited": False}}})
        + _frame({}, 2),
    ],
)
def test_stdout_rejects_invalid_process_streams(response):
    with pytest.raises(OSError):
        _bootstrap._stdout(response)


def test_read_token_extracts_and_validates():
    assert (
        _bootstrap._read_token(
            "noise\nDSH_WEB_TOKEN= abc_123- \n",
            "DSH_WEB_TOKEN=",
        )
        == "abc_123-"
    )
    with pytest.raises(OSError):
        _bootstrap._read_token("DSH_WEB_TOKEN=bad token", "DSH_WEB_TOKEN=")
    with pytest.raises(OSError):
        _bootstrap._read_token("nothing", "DSH_WEB_TOKEN=")


def test_approve_pairing_requires_uuid():
    bootstrap = Mock()
    with pytest.raises(OSError):
        _bootstrap._approve_pairing(bootstrap, "not-a-uuid")
    bootstrap.command.assert_not_called()
    request_id = "123e4567-e89b-12d3-a456-426614174000"
    _bootstrap._approve_pairing(bootstrap, request_id)
    assert bootstrap.command.call_args[0][0][-1] == request_id


def test_configure_dsh_model_writes_credentials_only_with_key():
    bootstrap = Mock()
    _bootstrap._configure_dsh_model(
        bootstrap,
        "https://m.test",
        "qwen",
        "secret",
    )
    assert bootstrap.command.call_count == 1
    puts = bootstrap.put_json.call_args_list
    assert [call[0][0] for call in puts] == [
        _bootstrap._DSH_CREDENTIALS,
        _bootstrap._DSH_PATCH,
    ]
    assert puts[0][0][1]["refs"]["DASHSCOPE_API_KEY"] == "secret"
    provider = puts[1][0][1][0]["config"]["providers"]["bailian-qwen"]
    assert provider["baseURL"] == "https://m.test"
    assert provider["models"] == [{"id": "qwen", "maxTokens": 8192}]

    bootstrap = Mock()
    _bootstrap._configure_dsh_model(bootstrap, "https://m.test", "qwen", "")
    assert bootstrap.command.call_count == 1
    assert [call[0][0] for call in bootstrap.put_json.call_args_list] == [
        _bootstrap._DSH_PATCH,
    ]


def test_openclaw_config_without_model_keeps_gateway_only():
    config = _bootstrap._openclaw_config(
        "https://origin",
        False,
        "",
        "",
        "",
        False,
    )
    assert set(config) == {"gateway"}
    assert config["gateway"]["controlUi"]["allowedOrigins"] == [
        "https://origin",
    ]
    assert config["gateway"]["auth"]["mode"] == "token"


def test_openclaw_config_with_key_uses_file_secret():
    config = _bootstrap._openclaw_config(
        "https://origin",
        True,
        "https://m.test",
        "qwen",
        "anthropic-messages",
        True,
    )
    provider = config["models"]["providers"]["bailian-qwen"]
    assert provider["api"] == "anthropic-messages"
    assert provider["apiKey"]["source"] == "file"
    assert (
        config["secrets"]["providers"]["sdkwebmodel"]["path"]
        == _bootstrap._OPENCLAW_KEY
    )
    assert (
        config["agents"]["defaults"]["model"]["primary"] == "bailian-qwen/qwen"
    )
    without_key = _bootstrap._openclaw_config(
        "https://origin",
        True,
        "https://m.test",
        "qwen",
        "",
        False,
    )
    assert "secrets" not in without_key
    assert (
        without_key["models"]["providers"]["bailian-qwen"]["api"]
        == "openai-completions"
    )


def test_start_openclaw_port_in_use_maps_error():
    bootstrap = Mock()
    bootstrap.command.side_effect = ["", "OPENCLAW_WEB_PORT_IN_USE\n"]
    with pytest.raises(SandboxAPIError) as error:
        _bootstrap._start_openclaw(
            bootstrap,
            "https://origin",
            True,
            "",
            "",
            "",
            "",
        )
    assert error.value.code == "WEB_UI_PORT_IN_USE"


def test_start_openclaw_writes_key_only_for_fresh_model():
    bootstrap = Mock()
    bootstrap.command.side_effect = ["", "OPENCLAW_WEB_TOKEN=tok-1\n"]
    token = _bootstrap._start_openclaw(
        bootstrap,
        "https://origin",
        True,
        "https://m.test",
        "qwen",
        "secret",
        "",
    )
    assert token == "tok-1"
    bootstrap.put_file.assert_called_once_with(
        _bootstrap._OPENCLAW_KEY,
        b"secret",
    )

    bootstrap = Mock()
    bootstrap.command.side_effect = ["", "OPENCLAW_WEB_TOKEN=tok-2\n"]
    _bootstrap._start_openclaw(
        bootstrap,
        "https://origin",
        False,
        "https://m.test",
        "qwen",
        "secret",
        "",
    )
    bootstrap.put_file.assert_not_called()


def _connection(**overrides):
    values = {
        "domain": "sbx.test",
        "envd_url": "https://envd.sbx.test",
        "envd_access_token": "envd-tok",
        "traffic_access_token": "traffic-tok",
    }
    values.update(overrides)
    return SandboxConnection(**values)


@pytest.mark.parametrize(
    "connection",
    [None, _connection(domain=None), _connection(envd_access_token=None)],
)
def test_prepare_requires_complete_connection(connection):
    with pytest.raises(OSError):
        _bootstrap.prepare(
            "sbx-unit",
            connection,
            OfficialImage.DEEPSEEK_HARNESS,
            True,
        )


def test_prepare_rejects_sandbox_id_that_breaks_host():
    with pytest.raises(OSError):
        _bootstrap.prepare(
            "sbx/evil",
            _connection(),
            OfficialImage.DEEPSEEK_HARNESS,
            True,
        )


def test_prepare_builds_dsh_route(monkeypatch):
    class FakeBootstrap:
        def __init__(self, sandbox_id, connection):
            self.sandbox_id = sandbox_id

        def start_dsh(self, host, fresh, model_url, model_id, model_key):
            assert host == "8080-sbx-unit.sbx.test"
            assert fresh is True
            return "dsh-tok"

    monkeypatch.setattr(_bootstrap, "_Bootstrap", FakeBootstrap)
    route = _bootstrap.prepare(
        "sbx-unit",
        _connection(),
        OfficialImage.DEEPSEEK_HARNESS,
        True,
    )
    assert route.upstream == "https://8080-sbx-unit.sbx.test/"
    assert route.login_token == "dsh-tok"
    assert route.openclaw is False
    assert route.headers == {"e2b-traffic-access-token": "traffic-tok"}
    assert "dsh-tok" not in repr(route)


def test_prepare_builds_openclaw_route(monkeypatch):
    seen = {}

    def fake_start(bootstrap, origin, fresh, model_url, model_id, key, api):
        seen.update(origin=origin, fresh=fresh, model_url=model_url)
        return "oc-tok"

    monkeypatch.setattr(_bootstrap, "_start_openclaw", fake_start)
    monkeypatch.setattr(
        _bootstrap,
        "_Bootstrap",
        lambda sandbox_id, connection: SimpleNamespace(),
    )
    route = _bootstrap.prepare(
        "sbx-unit",
        _connection(),
        OfficialImage.OPENCLAW,
        False,
        "https://m.test",
        "qwen",
        "secret",
        "anthropic-messages",
    )
    assert seen == {
        "origin": "https://18789-sbx-unit.sbx.test",
        "fresh": False,
        "model_url": "https://m.test",
    }
    assert route.openclaw is True
    assert route.headers["x-access-token"] == "envd-tok"
    assert route.headers["e2b-sandbox-id"] == "sbx-unit"
    assert route.headers["e2b-sandbox-port"] == "18789"


# --- model validation --------------------------------------------------------


def test_record_from_dict_maps_validation_error():
    with pytest.raises(SandboxAPIError) as error:
        SandboxInfo.from_dict({"state": "running"})
    assert error.value.code == "INVALID_RESPONSE"


def test_model_config_trims_and_defaults():
    config = ModelConfig(base_url=" https://m.test/ ", api_key="  ")
    assert config.base_url == "https://m.test"
    assert config.model_id == "qwen3.7-plus"
    assert config.api_key is None
    assert "secret" not in repr(
        ModelConfig(base_url="https://m.test", api_key="secret"),
    )
    with pytest.raises(ValueError):
        ModelConfig(model_id="qwen")


def test_launch_request_selection_rules():
    request = LaunchRequest(image=OfficialImage.OPENCLAW)
    assert request.harness_type == "openclaw"
    assert request.image_name == "openclaw"
    assert "image" not in request.to_dict()
    with pytest.raises(ValueError):
        LaunchRequest(image=OfficialImage.BROWSER)
    with pytest.raises(ValueError):
        LaunchRequest(
            image=OfficialImage.OPENCLAW,
            harness_type="deepseek-harness",
        )
    with pytest.raises(ValueError):
        LaunchRequest(harness_type="codex")
    with pytest.raises(ValueError):
        LaunchRequest(
            harness_type="openclaw",
            template_id="tpl-unit",
            image_name="c",
        )
    with pytest.raises(ValueError):
        LaunchRequest(harness_type="openclaw", runtime_budget_seconds=299)
    assert (
        LaunchRequest(
            harness_type="openclaw",
            runtime_budget_seconds=300,
        ).runtime_budget_seconds
        == 300
    )


def test_launch_request_with_only_sandbox_id():
    request = LaunchRequest(sandbox_id="sbx-unit")
    assert request.to_dict() == {"sandbox_id": "sbx-unit"}


def test_launch_request_preserves_sandbox_id_and_model_config():
    model = ModelConfig(base_url="https://m.test", model_id="qwen")
    request = LaunchRequest(sandbox_id="sbx:unit", model_config=model)
    assert request.to_dict() == {
        "sandbox_id": "sbx:unit",
        "model_config": model.to_dict(),
    }


def test_launch_request_attaches_existing_sandbox():
    request = LaunchRequest(
        image=OfficialImage.DEEPSEEK_HARNESS,
        sandbox_id="sbx-unit",
        runtime_budget_seconds=7200,
    )
    data = request.to_dict()
    assert data["sandbox_id"] == "sbx-unit"
    assert data["runtime_budget_seconds"] == 7200
    assert "harness_type" not in data
    assert "image_name" not in data
    for setting in (
        {"template_id": "tpl-unit"},
        {"image_name": "deepseek-harness"},
        {"image_url": "https://images.test/dsh:v1"},
        {"template_name": "personal"},
        {"compute": Compute(cpu=1, memory_mib=2048)},
    ):
        with pytest.raises(ValueError):
            LaunchRequest(
                harness_type="openclaw",
                sandbox_id="sbx-unit",
                **setting,
            )


@pytest.mark.parametrize(
    "sandbox_id",
    [" ", " sbx", "sbx ", "../other", "..", "sbx/id", "sbx\nunit", "x" * 257],
)
def test_launch_request_rejects_invalid_sandbox_id(sandbox_id):
    with pytest.raises(ValueError):
        LaunchRequest(harness_type="openclaw", sandbox_id=sandbox_id)


def test_file_mount_requires_workspace_upload_path():
    mount = FileMount(
        origin_file_id="file-1",
        mount_path="/home/user/workspace/uploads/a.txt",
    )
    assert mount.to_dict()["mountPath"] == "/home/user/workspace/uploads/a.txt"
    for path in (
        "/home/user/other/a.txt",
        "/home/user/workspace/uploads/",
        "/home/user/workspace/uploads/../a",
        "/home/user/workspace/uploads/a\nb",
    ):
        with pytest.raises(ValueError):
            FileMount(origin_file_id="file-1", mount_path=path)


def test_template_create_harness_and_model_wire_fields():
    request = TemplateCreateRequest(
        name="t",
        image=OfficialImage.DEEPSEEK_HARNESS,
        harness_type="dsh",
        cpu_count=2,
        memory_mb=2048,
        model_config=ModelConfig(base_url="https://m.test", api_key="secret"),
    )
    data = request.to_dict()
    assert data["modelConfig"] == {
        "modelName": "qwen3.7-plus",
        "baseUrl": "https://m.test",
        "apiKey": "secret",
    }
    assert "image" not in data
    with pytest.raises(ValueError):
        TemplateCreateRequest(
            name="t",
            image=OfficialImage.OPENCLAW,
            harness_type="dsh",
            cpu_count=2,
            memory_mb=2048,
        )
    with pytest.raises(ValueError):
        TemplateCreateRequest(
            name="t",
            image=OfficialImage.BROWSER,
            harness_type="dsh",
            cpu_count=2,
            memory_mb=2048,
        )
    empty = TemplateCreateRequest(
        name="t",
        cpu_count=2,
        memory_mb=2048,
        model_config=ModelConfig(),
    )
    assert "modelConfig" not in empty.to_dict()
    with pytest.raises(ValueError):
        TemplateCreateRequest(name="  ", cpu_count=2, memory_mb=2048)
    with pytest.raises(ValueError):
        TemplateCreateRequest(
            name="t",
            cpu_count=2,
            memory_mb=2048,
            auto_pause_time=299,
        )


def test_template_update_requires_paired_compute():
    with pytest.raises(ValueError):
        TemplateUpdateRequest(cpu_count=2)
    with pytest.raises(ValueError):
        TemplateUpdateRequest(memory_mb=2048)
    assert TemplateUpdateRequest(cpu_count=2, memory_mb=2048).to_dict() == {
        "cpuCount": 2,
        "memoryMB": 2048,
    }
    with pytest.raises(ValueError):
        TemplateUpdateRequest(name="   ")


def test_sandbox_create_request_validation():
    request = SandboxCreateRequest(
        template_id="tpl-unit",
        timeout=600,
        secure=True,
    )
    assert request.to_dict() == {
        "templateID": "tpl-unit",
        "timeout": 600,
        "secure": True,
    }
    with pytest.raises(ValueError):
        SandboxCreateRequest(template_id="bad/id")
    with pytest.raises(ValueError):
        SandboxCreateRequest(template_id="tpl-unit", timeout=0)


def test_template_info_tolerates_null_collections_and_names():
    info = TemplateInfo.from_dict(
        {
            "templateID": "tpl-unit",
            "names": ["alias"],
            "envConfig": None,
            "mntConfig": None,
            "builds": None,
        },
    )
    assert info.name == "alias"
    assert info.env_config == {}
    assert info.mounts == []
    assert info.builds == []


def test_sandbox_info_flattens_connection_and_hides_credentials():
    info = SandboxInfo.from_dict(CONNECTED)
    assert info.connection.envd_access_token == "envd-tok"
    assert info.connection.traffic_access_token == "traffic-tok"
    assert info.metadata == {}
    text = repr(info)
    assert "envd-tok" not in text
    assert "traffic-tok" not in text
    assert SandboxInfo.from_dict(dict(INSTANCE, metadata=None)).metadata == {}


def test_turn_result_text_joins_text_blocks():
    result = TurnResult.from_dict(
        {
            "turn_id": "ar-unit",
            "status": "completed",
            "output": [
                {"type": "text", "text": "a"},
                {"type": "tool"},
                {"type": "text", "text": "b"},
            ],
        },
    )
    assert result.text == "ab"
    assert result.id == "ar-unit"


def test_upload_request_and_ticket_rules():
    assert UploadRequest(filename="a.txt", size_bytes=3).to_dict() == {
        "filename": "a.txt",
        "size_bytes": 3,
    }
    with pytest.raises(ValueError):
        UploadRequest(filename="a/b.txt")
    with pytest.raises(ValueError):
        UploadRequest(filename="a.txt", size_bytes=0)
    ticket = UploadTicket.from_dict(
        {"id": "up-1", "upload_url": "https://oss.test/put?sig=secret"},
    )
    assert "secret" not in repr(ticket)


def test_compute_requires_positive_strict_ints():
    assert Compute(cpu=2, memory_mib=2048).to_dict() == {
        "cpu": 2,
        "memory_mib": 2048,
    }
    with pytest.raises(ValueError):
        Compute(cpu=0, memory_mib=2048)
    with pytest.raises(ValueError):
        Compute(cpu="2", memory_mib=2048)


# --- async facets ------------------------------------------------------------


@asynccontextmanager
async def _async_sandbox(handler, **kwargs):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        async with AsyncSandboxClient(
            base_url=BASE,
            api_key="platform-key",
            http_client=pool,
            **kwargs,
        ) as client:
            yield client


@pytest.mark.asyncio
async def test_async_templates_create_wait_and_delete():
    calls = []
    routes = {
        ("GET", "/sandbox/images/openclaw"): {
            "imageName": "openclaw",
            "imageUrl": "https://images.test/oc",
        },
        ("POST", "/sandbox/v3/templates"): {
            "templateID": "tpl-unit",
            "buildID": "b1",
        },
        ("GET", "/sandbox/templates/tpl-unit/builds/b1/status"): {
            "status": "READY",
        },
        ("DELETE", "/sandbox/templates/tpl-unit"): None,
    }
    async with _async_sandbox(
        _router(routes, calls),
        poll_interval=0.01,
    ) as client:
        template = await client.templates.create(
            TemplateCreateRequest(
                name="t",
                image=OfficialImage.OPENCLAW,
                cpu_count=2,
                memory_mb=2048,
            ),
        )
        assert template.id == "tpl-unit"
        assert (
            await client.templates.wait_ready("tpl-unit", "b1", timeout=5)
        ).ready
        await client.templates.delete("tpl-unit")
    assert calls[-1] == ("DELETE", "/sandbox/templates/tpl-unit")


@pytest.mark.asyncio
async def test_async_sandbox_lifecycle():
    routes = {
        ("POST", "/sandbox/sandboxes"): INSTANCE,
        ("GET", "/sandbox/v2/sandboxes"): [INSTANCE],
        ("POST", "/sandbox/sandboxes/sbx-unit/connect"): CONNECTED,
        ("POST", "/sandbox/sandboxes/sbx-unit/pause"): None,
        ("POST", "/sandbox/sandboxes/sbx-unit/resume"): CONNECTED,
        ("GET", "/sandbox/sandboxes/sbx-unit"): CONNECTED,
        ("DELETE", "/sandbox/sandboxes/sbx-unit"): None,
    }
    async with _async_sandbox(_router(routes)) as client:
        handle = await client.sandboxes.create(
            SandboxCreateRequest(template_id="tpl-unit"),
        )
        assert (await client.sandboxes.list(state="running"))[
            0
        ].id == "sbx-unit"
        connected = await handle.connect()
        assert connected.connection.envd_access_token == "envd-tok"
        await handle.pause()
        assert (await handle.resume()).connection.domain == "sbx.test"
        assert (await handle.get()).state == "running"
        await handle.release()


@pytest.mark.asyncio
async def test_async_template_files_upload_and_download(tmp_path):
    source = tmp_path / "data.bin"
    source.write_bytes(b"payload")
    target = tmp_path / "out.bin"

    def handle(request):
        if request.method == "PUT":
            assert request.url.host == "oss.test"
            assert request.content == b"payload"
            return httpx.Response(200)
        if request.url.path == PREFIX + "/files":
            return httpx.Response(
                200,
                json={
                    "id": "file-unit",
                    "status": "pending",
                    "upload_url": "https://oss.test/obj?sig=1",
                },
            )
        if request.url.path == PREFIX + "/files/file-unit/complete":
            return httpx.Response(
                200,
                json={"id": "file-unit", "status": "available"},
            )
        if request.url.path == PREFIX + "/files/file-unit/content":
            return httpx.Response(200, content=b"downloaded")
        raise AssertionError(request.url.path)

    async with _async_sandbox(handle) as client:
        ticket = await client.template_files.prepare_upload(
            UploadRequest(filename="data.bin", size_bytes=7),
        )
        await client.template_files.upload_content(ticket, source)
        file = await client.template_files.complete("file-unit")
        assert file.status == "available"
        assert (
            await client.template_files.download("file-unit", target) == target
        )
    assert target.read_bytes() == b"downloaded"


@pytest.mark.asyncio
async def test_async_template_files_multipart_upload_and_wait(tmp_path):
    source = tmp_path / "data.bin"
    source.write_bytes(b"payload")
    statuses = iter(["pending", "available"])

    def handle(request):
        if request.url.path == PREFIX + "/files":
            assert b"payload" in request.content
            return httpx.Response(
                200,
                json={"id": "file-unit", "status": "pending"},
            )
        return httpx.Response(
            200,
            json={"id": "file-unit", "status": next(statuses)},
        )

    async with _async_sandbox(handle, poll_interval=0.01) as client:
        file = await client.template_files.upload(source)
        assert file.id == "file-unit"
        ready = await client.template_files.wait_available(
            "file-unit",
            timeout=5,
        )
        assert ready.status == "available"


@pytest.mark.asyncio
async def test_async_agents_launch_submit_and_turn():
    routes = dict(LAUNCH_ROUTES)
    routes[("POST", "/agent-runtime/sessions/as-unit/turns")] = {
        "turn_id": "ar-unit",
    }
    routes[("GET", "/agent-runtime/turns/ar-unit")] = {
        "turn_id": "ar-unit",
        "status": "SUCCEEDED",
        "output": [{"type": "text", "text": "ok"}],
    }
    routes[("POST", "/agent-runtime/turns/ar-unit/cancel")] = {
        "turn_id": "ar-unit",
        "status": "CANCELLED",
    }
    async with _async_sandbox(_router(routes)) as client:
        handle = await client.agents.launch(_launch_request(), timeout=5)
        assert handle.default_session.id == "as-unit"
        turn = await handle.default_session.submit("hi", 60)
        result = await turn.wait(timeout=5)
        assert result.text == "ok"
        assert (await turn.cancel()).status == "CANCELLED"


@pytest.mark.asyncio
async def test_async_launch_failure_carries_code():
    routes = dict(LAUNCH_ROUTES)
    routes[("GET", "/agent-runtime/operations/op-start")] = {
        "operation_id": "op-start",
        "status": "FAILED",
        "error": {"code": "QUOTA_EXCEEDED"},
    }
    async with _async_sandbox(_router(routes)) as client:
        with pytest.raises(SandboxAPIError) as error:
            await client.agents.launch(_launch_request(), timeout=5)
    assert error.value.code == "QUOTA_EXCEEDED"


@pytest.mark.asyncio
async def test_async_agents_upload(tmp_path):
    source = tmp_path / "data.txt"
    source.write_bytes(b"abc")
    response = {
        "file_id": "f1",
        "instance_id": "ai-unit",
        "name": "data.txt",
        "path": "/home/user/workspace/uploads/data.txt",
        "size_bytes": 3,
    }
    async with _async_sandbox(_router(_upload_routes(response))) as client:
        agent = await client.agents.connect("ai-unit")
        uploaded = await agent.upload(source)
    assert uploaded.id == "f1"


@pytest.mark.asyncio
async def test_async_release_waits_for_operation():
    routes = {
        ("DELETE", "/agent-runtime/instances/ai-unit"): {
            "operation_id": "op-del",
        },
        ("GET", "/agent-runtime/operations/op-del"): {
            "operation_id": "op-del",
            "status": "SUCCEEDED",
        },
    }
    async with _async_sandbox(_router(routes)) as client:
        operation = await client.agents.release("ai-unit")
        assert (await operation.wait(timeout=5)).status == "SUCCEEDED"


@pytest.mark.asyncio
async def test_async_open_web_ui_rejects_closed_client():
    with _sandbox(_router({})) as client:
        client.close()
        with pytest.raises(ValueError):
            await web_ui_module.async_open_web_ui(
                client.sandboxes,
                client._transport,
                OfficialImage.OPENCLAW,
            )
