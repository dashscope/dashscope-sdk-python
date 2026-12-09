# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""AgentStudio management wire contracts, using only an in-memory HTTP pool."""

import inspect
import json
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
import pytest

from dashscope import AsyncClient, Client
from dashscope.applications import agentstudio
from dashscope.errors import APIStatusError, APITimeoutError


async def _result(value):
    return await value if inspect.isawaitable(value) else value


@asynccontextmanager
async def _studio(asynchronous, handler, *, mounted=False, **options):
    async with AsyncExitStack() as stack:
        enter = (
            stack.enter_async_context if asynchronous else stack.enter_context
        )
        pool_cls = httpx.AsyncClient if asynchronous else httpx.Client
        pool = await _result(
            enter(
                pool_cls(
                    transport=httpx.MockTransport(handler),
                    follow_redirects=True,
                ),
            ),
        )
        if mounted:
            cls = AsyncClient if asynchronous else Client
        else:
            cls = (
                agentstudio.AsyncClient if asynchronous else agentstudio.Client
            )
        client = await _result(
            enter(
                cls(
                    api_key="test",
                    base_url="https://primary.test/api/v1",
                    http_client=pool,
                    **options,
                ),
            ),
        )
        yield client.agentstudio if mounted else client


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_run_failure_is_resource_data_not_http_failure(asynchronous):
    run = {
        "type": "deployment_run",
        "id": "run-1",
        "status": "failed",
        "error": {"code": "RUN_FAILED", "message": "failed"},
    }
    async with _studio(
        asynchronous,
        lambda _: httpx.Response(200, json=run),
    ) as client:
        result = await _result(client.deployment_runs.retrieve("run-1"))
        assert result.status == "failed"
        assert result.error.code == "RUN_FAILED"
    for body in (
        {"type": "error", "error": run["error"]},
        {"error": run["error"]},
    ):
        async with _studio(
            asynchronous,
            lambda _, body=body: httpx.Response(200, json=body),
        ) as client:
            with pytest.raises(APIStatusError):
                await _result(client.deployment_runs.retrieve("run-1"))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_writes_not_replayed_but_reads_keep_retry_budget(asynchronous):
    calls = []

    def handler(request):
        calls.append(request.method)
        if calls.count(request.method) == 1:
            return httpx.Response(
                503,
                json={"type": "error"},
                headers={"Retry-After": "0"},
            )
        return httpx.Response(200, json={"id": "s"})

    async with _studio(asynchronous, handler, max_retries=2) as client:
        with pytest.raises(APIStatusError) as error:
            await _result(
                client.sessions.events.send(
                    "s",
                    [agentstudio.user_message("one")],
                ),
            )
        assert error.value.status_code == 503
        assert (await _result(client.sessions.retrieve("s"))).id == "s"
        assert calls == ["POST", "GET", "GET"]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.asyncio
async def test_redirect_is_not_a_resource_or_download(asynchronous, binary):
    def redirect(request):
        if request.url.path.endswith("/elsewhere"):
            return httpx.Response(200, json={})
        return httpx.Response(
            307,
            headers={"x-request-id": "redirect-id", "Location": "/elsewhere"},
            content=b"redirect page",
        )

    async with _studio(asynchronous, redirect) as client:
        with pytest.raises(APIStatusError) as error:
            await _result(
                client.files.download("f")
                if binary
                else client.sessions.retrieve("s"),
            )
        assert error.value.status_code == 307
        assert error.value.request_id == "redirect-id"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_text_view_and_timeout(asynchronous):
    reads = []

    def events(request):
        reads.append(request.extensions["timeout"]["read"])
        frames = [
            {
                "type": "message",
                "role": role,
                "content": [{"type": "text", "text": role}],
            }
            for role in ("user", "tool", "assistant")
        ]
        # The status block need not be the first content block.
        frames.append(
            {
                "type": "session_status",
                "content": [
                    {"type": "text", "text": "status"},
                    {"type": "data", "data": {"session_status": "idle"}},
                ],
            },
        )
        frames.append(frames[2])
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(f)}\n\n" for f in frames),
            headers={"Content-Type": "text/event-stream"},
        )

    async with _studio(asynchronous, events, timeout=7.0) as client:
        for override in (None, 2.0):
            stream = await _result(
                client.sessions.events.stream("s", timeout=override),
            )
            async with AsyncExitStack() as stack:
                if asynchronous:
                    await stack.enter_async_context(stream)
                    text = [chunk async for chunk in stream.text_stream]
                else:
                    stack.enter_context(stream)
                    text = list(stream.text_stream)
                assert text == ["assistant"]
        assert reads == [7.0, 2.0]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_mounted_studio_honors_dedicated_endpoint(
    asynchronous,
    monkeypatch,
):
    urls = []
    monkeypatch.setenv(
        "DASHSCOPE_AGENTSTUDIO_URL",
        "https://studio.test/dedicated",
    )

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"id": "s"})

    async with _studio(asynchronous, handler, mounted=True) as client:
        await _result(client.sessions.retrieve("s"))
    assert urls == ["https://studio.test/dedicated/sessions/s"]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_download_read_failure_is_a_traced_sdk_error(asynchronous):
    class BrokenBody(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __iter__(self):
            yield b"partial"
            raise httpx.ReadTimeout("broken download")

        async def __aiter__(self):
            for chunk in self:
                yield chunk

    response = httpx.Response(
        200,
        stream=BrokenBody(),
        headers={"x-request-id": "file-read"},
    )
    async with _studio(asynchronous, lambda _: response) as client:
        with pytest.raises(APITimeoutError) as error:
            await _result(client.files.download("f"))
        assert error.value.request_id == "file-read"
        assert response.is_closed


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_non_sse_response_is_an_sdk_stream_error(asynchronous):
    response = httpx.Response(
        200,
        json={},
        headers={"x-request-id": "wrong-stream"},
    )
    async with _studio(asynchronous, lambda _: response) as client:
        stream = await _result(client.sessions.events.stream("s"))
        with pytest.raises(agentstudio.StreamError) as error:
            if asynchronous:
                async for _ in stream:
                    pytest.fail("unexpected event")
            else:
                list(stream)
        assert error.value.request_id == "wrong-stream"
        assert response.is_closed


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_standalone_studio_respects_sdk_workspace_and_region(
    asynchronous,
    monkeypatch,
):
    from dashscope import settings

    monkeypatch.delenv("DASHSCOPE_AGENTSTUDIO_URL", raising=False)
    monkeypatch.delenv("AGENTSTUDIO_URL", raising=False)
    monkeypatch.delenv("DASHSCOPE_WORKSPACE", raising=False)
    monkeypatch.setenv("DASHSCOPE_REGION", "ap-southeast-1")
    monkeypatch.setitem(settings._explicit, "workspace", "ws-test")
    cls = agentstudio.AsyncClient if asynchronous else agentstudio.Client
    async with AsyncExitStack() as stack:
        enter = (
            stack.enter_async_context if asynchronous else stack.enter_context
        )
        client = await _result(enter(cls(api_key="test")))
        assert client.transport.base_url == (
            "https://ws-test.ap-southeast-1.maas.aliyuncs.com/api/v1/agentstudio"
        )
