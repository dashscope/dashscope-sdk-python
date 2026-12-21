# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Sandbox public HTTP contracts and runnable recipe cleanup, without a cloud."""

import json
from contextlib import contextmanager
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

import dashscope
from dashscope import AsyncClient, Client
from dashscope.agentstudio.sandbox import (
    ConnectionOptions,
    LaunchRequest,
    ModelConfig,
    OfficialImage,
    SandboxAPIError,
    SandboxCreateRequest,
    SandboxesClient,
    SandboxInfo,
    TemplateCreateRequest,
    TemplateFile,
    TemplateInfo,
    TurnResult,
)

BASE = "https://sandbox.test/api/v1"
PREFIX = "/api/v1/agentstudio"
INSTANCE = {"sandboxID": "sbx-unit", "state": "running"}


def _http(handler):
    def checked(request):
        assert request.headers["Authorization"] == "Bearer platform-key"
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(checked))


@contextmanager
def _client(handler):
    with _http(handler) as pool, Client(
        api_key="platform-key",
        base_url=BASE,
        http_client=pool,
    ) as client:
        yield client


def _response(request, routes):
    key = (request.method, request.url.path.removeprefix(PREFIX))
    assert key in routes, key
    value = routes[key]
    if isinstance(value, httpx.Response):
        return value
    if request.url.path.startswith(PREFIX + "/agent-runtime/"):
        value = {"data": value}
    return (
        httpx.Response(204)
        if value is None
        else httpx.Response(
            200,
            json=value,
        )
    )


@pytest.mark.parametrize("image", list(OfficialImage))
def test_official_template_resolves_current_catalogue(image):
    requests = []
    selected_url = "https://registry.test/" + image.value + ":catalogue-head"

    def handle(request):
        requests.append(request)
        if request.method == "GET":
            assert (
                request.url.path == PREFIX + "/sandbox/images/" + image.value
            )
            return httpx.Response(
                200,
                json={
                    "imageName": image.value,
                    "imageUrl": selected_url,
                },
            )
        assert request.method == "POST"
        assert request.url.path == PREFIX + "/sandbox/v3/templates"
        return httpx.Response(202, json={"templateID": "tpl-unit"})

    with _client(handle) as client:
        result = client.agentstudio.sandbox.templates.create(
            TemplateCreateRequest(
                name="test",
                image=image,
                cpu_count=1,
                memory_mb=2048,
            ),
        )
    assert isinstance(result, TemplateInfo) and result.id == "tpl-unit"
    body = json.loads(requests[-1].content)
    assert body["imageName"] == image.value
    assert body["fromImage"] == selected_url
    if image.supports_agent:
        assert body["imageType"] == "MANAGED"
        assert body["harnessType"] == (
            "dsh" if image is OfficialImage.DEEPSEEK_HARNESS else "openclaw"
        )


def test_instance_connection_uses_timeout_and_explicit_release():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=INSTANCE)

    with _client(handle) as client:
        sandbox = client.agentstudio.sandbox.sandboxes
        instance = sandbox.create(
            SandboxCreateRequest(template_id="tpl-unit", timeout=600),
        )
        assert instance.connect() is instance
        assert instance.connect(ConnectionOptions(timeout=900)) is instance
        assert isinstance(instance.get(), SandboxInfo)
        instance.release()
    assert json.loads(requests[0].content)["timeout"] == 600
    assert json.loads(requests[1].content) == {}
    assert json.loads(requests[2].content) == {"timeout": 900}
    assert all(
        "lifetime" not in request.content.decode() for request in requests
    )
    assert requests[-1].method == "DELETE"
    assert requests[-1].url.path == PREFIX + "/sandbox/sandboxes/sbx-unit"


@pytest.mark.parametrize(
    "model",
    [
        None,
        ModelConfig(base_url="https://model.test/v1"),
        ModelConfig(base_url="https://model.test/v1", api_key="model-key"),
    ],
)
def test_launch_keeps_model_credentials_independent_of_platform_key(model):
    def handle(request):
        assert request.url.path == PREFIX + "/agent-runtime/instances"
        body = json.loads(request.content)
        assert body["image_name"] == "deepseek-harness"
        assert "image_url" not in body
        assert "platform-key" not in request.content.decode()
        if model is not None and model.api_key:
            assert body["model_config"]["api_key"] == "model-key"
        else:
            assert "api_key" not in body.get("model_config", {})
        return httpx.Response(
            202,
            json={
                "data": {
                    "instance_id": "ai-unit",
                    "operation_id": "op-unit",
                },
            },
        )

    with _client(handle) as client:
        accepted = client.agentstudio.sandbox.agents.launch_async(
            LaunchRequest(
                image=OfficialImage.DEEPSEEK_HARNESS,
                model_config=model,
            ),
        )
        assert accepted.instance_id == "ai-unit"


def test_turn_callback_resumes_sse_and_returns_typed_result():
    events = [
        {
            "turn_id": "ar-unit",
            "sequence": 2,
            "type": "message.delta",
            "payload": {"delta": "你好"},
        },
        {"turn_id": "ar-unit", "sequence": 3, "type": "turn.completed"},
    ]

    def handle(request):
        path = request.url.path
        if request.method == "POST":
            assert path == PREFIX + "/agent-runtime/sessions/as-unit/turns"
            return httpx.Response(202, json={"data": {"turn_id": "ar-unit"}})
        assert request.method == "GET"
        if path.endswith("/events"):
            assert request.url.params["after_seq"] == "1"
            assert request.headers["Last-Event-ID"] == "ar-unit:1"
            data = "".join(
                "data: " + json.dumps(event) + "\n\n" for event in events
            )
            return httpx.Response(
                200,
                text=data,
                headers={
                    "Content-Type": "text/event-stream",
                },
            )
        assert path == PREFIX + "/agent-runtime/turns/ar-unit"
        return httpx.Response(
            200,
            json={
                "data": {
                    "turn_id": "ar-unit",
                    "status": "SUCCEEDED",
                    "output": [{"type": "text", "text": "56"}],
                },
            },
        )

    with _client(handle) as client:
        turn = client.agentstudio.sandbox.agents.session("as-unit").submit(
            "7乘8",
        )
        received = []
        with turn.subscribe(received.append, after_sequence=1) as stream:
            stream.wait(timeout=5)
        assert received == events and stream.last_sequence == 3
        assert received[0]["payload"]["delta"] == "你好"
        result = turn.wait()
        assert isinstance(result, TurnResult) and result.text == "56"


def test_template_file_upload_preserves_chinese_filename_and_content(tmp_path):
    source = tmp_path / "中文资料.txt"
    source.write_text("附件内容", encoding="utf-8")

    def handle(request):
        assert request.method == "POST"
        assert request.url.path == PREFIX + "/files"
        assert "multipart/form-data" in request.headers["Content-Type"]
        body = request.read()
        assert source.name.encode() in body and source.read_bytes() in body
        assert b"sandbox_template" in body
        return httpx.Response(
            200,
            json={"id": "file-unit", "status": "available"},
        )

    with _client(handle) as client:
        file = client.agentstudio.sandbox.template_files.upload(source)
        assert isinstance(file, TemplateFile) and file.id == "file-unit"


def test_api_error_preserves_status_code_and_request_id():
    with _http(
        lambda request: httpx.Response(
            409,
            json={
                "error": {
                    "code": "TEMPLATE_IN_USE",
                    "message": "Template is in use",
                },
                "request_id": "req-unit",
            },
        ),
    ) as pool, Client(
        api_key="platform-key",
        base_url=BASE,
        http_client=pool,
    ) as client:
        with pytest.raises(SandboxAPIError) as error:
            client.agentstudio.sandbox.templates.delete("tpl-unit")
    assert error.value.status_code == 409
    assert error.value.code == "TEMPLATE_IN_USE"
    assert error.value.request_id == "req-unit"


def test_sandbox_close_preserves_parent_borrowed_http_pool():
    with _http(lambda request: httpx.Response(200, json={"data": []})) as pool:
        with Client(
            api_key="platform-key",
            base_url=BASE,
            http_client=pool,
        ) as client:
            sandbox = client.agentstudio.sandbox
            sandbox.close()
            assert not pool.is_closed
            assert list(client.agentstudio.agents.list()) == []
        assert not pool.is_closed
    assert pool.is_closed


@pytest.mark.asyncio
async def test_async_public_facet_and_borrowed_pool_lifecycle():
    def handle(request):
        assert request.url.path == PREFIX + "/sandbox/v2/sandboxes"
        assert request.headers["Authorization"] == "Bearer platform-key"
        return httpx.Response(200, json=[INSTANCE])

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle),
    ) as pool:
        async with AsyncClient(
            api_key="platform-key",
            base_url=BASE,
            http_client=pool,
        ) as client:
            sandbox = client.agentstudio.sandbox
            values = await sandbox.sandboxes.list()
            assert isinstance(values[0], SandboxInfo)
            await sandbox.aclose()
            assert not pool.is_closed
        assert not pool.is_closed
    assert pool.is_closed


def _run_recipe(monkeypatch, name, handler):
    monkeypatch.setenv("DASHSCOPE_AGENTSTUDIO_URL", BASE)
    monkeypatch.setenv("DASHSCOPE_MODEL_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("DASHSCOPE_MODEL_API_KEY", "model-key")
    with _http(handler) as pool:
        monkeypatch.setattr(
            dashscope,
            "Client",
            lambda **kwargs: Client(
                api_key="platform-key",
                http_client=pool,
                **kwargs,
            ),
        )
        path = Path(__file__).parents[1] / "examples/03_agent_recipes" / name
        runpy.run_path(str(path))["main"]()


@pytest.mark.parametrize("failure", [False, True])
def test_lifecycle_recipe_releases_instance_before_template(
    monkeypatch,
    failure,
):
    calls = []
    routes = {
        ("GET", "/sandbox/images/code-interpreter-v1"): {
            "imageName": "code-interpreter-v1",
            "imageUrl": "https://registry.test/current",
        },
        ("POST", "/sandbox/v3/templates"): {
            "id": "tpl-unit",
            "buildID": "build-unit",
        },
        ("GET", "/sandbox/templates/tpl-unit/builds/build-unit/status"): {
            "status": "READY",
        },
        ("POST", "/sandbox/sandboxes"): INSTANCE,
        ("POST", "/sandbox/sandboxes/sbx-unit/connect"): INSTANCE,
        ("GET", "/sandbox/sandboxes/sbx-unit"): httpx.Response(500)
        if failure
        else INSTANCE,
        ("DELETE", "/sandbox/sandboxes/sbx-unit"): None,
        ("DELETE", "/sandbox/templates/tpl-unit"): None,
    }

    def handle(request):
        calls.append((request.method, request.url.path.removeprefix(PREFIX)))
        return _response(request, routes)

    if failure:
        with pytest.raises(SandboxAPIError):
            _run_recipe(monkeypatch, "agentstudio_sandbox.py", handle)
    else:
        _run_recipe(monkeypatch, "agentstudio_sandbox.py", handle)
    assert calls[-2:] == [
        ("DELETE", "/sandbox/sandboxes/sbx-unit"),
        ("DELETE", "/sandbox/templates/tpl-unit"),
    ]


@pytest.mark.parametrize("status", ["SUCCEEDED", "FAILED"])
def test_agent_recipe_releases_after_success_or_failed_turn(
    monkeypatch,
    status,
):
    calls = []
    routes = {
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
        ("POST", "/agent-runtime/sessions/as-unit/turns"): {
            "turn_id": "ar-unit",
        },
        ("GET", "/agent-runtime/turns/ar-unit"): {
            "turn_id": "ar-unit",
            "status": status,
            "output": [{"type": "text", "text": "56"}],
        },
        ("DELETE", "/agent-runtime/instances/ai-unit"): {
            "operation_id": "op-release",
        },
        ("GET", "/agent-runtime/operations/op-release"): {
            "operation_id": "op-release",
            "status": "SUCCEEDED",
        },
    }

    def handle(request):
        calls.append((request.method, request.url.path.removeprefix(PREFIX)))
        return _response(request, routes)

    if status == "FAILED":
        with pytest.raises(RuntimeError, match="FAILED"):
            _run_recipe(monkeypatch, "agentstudio_sandbox_agent.py", handle)
    else:
        _run_recipe(monkeypatch, "agentstudio_sandbox_agent.py", handle)
    assert ("DELETE", "/agent-runtime/instances/ai-unit") in calls


@pytest.mark.parametrize("reuse", [False, True])
def test_web_ui_recipe_closes_and_preserves_reused_model_settings(
    monkeypatch,
    reuse,
    capsys,
):
    preview = SimpleNamespace(
        sandbox_id="sbx-unit",
        preview_url="http://127.0.0.1:8765",
        close=Mock(),
    )
    opened = Mock(return_value=preview)
    browser = Mock()
    monkeypatch.setattr(SandboxesClient, "open_web_ui", opened)
    monkeypatch.setattr("webbrowser.open", browser)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    if reuse:
        monkeypatch.setenv("DASHSCOPE_SANDBOX_ID", "sbx-existing")
    else:
        monkeypatch.delenv("DASHSCOPE_SANDBOX_ID", raising=False)
    _run_recipe(monkeypatch, "agentstudio_sandbox_web_ui.py", None)
    options = opened.call_args.args[-1]
    assert options.sandbox_id == ("sbx-existing" if reuse else None)
    assert options.model_api_key == (None if reuse else "model-key")
    browser.assert_called_once_with(preview.preview_url)
    preview.close.assert_called_once_with()
    output = capsys.readouterr().out
    assert preview.preview_url in output
    assert "platform-key" not in output and "model-key" not in output
