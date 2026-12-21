# -*- coding: utf-8 -*-
"""None-valued headers strip client-default and caller headers per request."""

import httpx
import pytest

from dashscope.transport import AsyncTransport, SyncTransport


def _echo_pool():
    def handler(request):
        return httpx.Response(200, json={"seen": dict(request.headers)})

    return httpx.Client(
        headers={"X-DashScope-WorkSpace": "ws-pool"},
        transport=httpx.MockTransport(handler),
    )


def test_none_strips_client_default_header():
    with _echo_pool() as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = transport.request(
            "GET",
            "/x",
            headers={"X-DashScope-WorkSpace": None},
        )
        assert "x-dashscope-workspace" not in resp.json()["seen"]


def test_none_strips_caller_supplied_header():
    with _echo_pool() as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = transport.request(
            "GET",
            "/x",
            headers={"X-Custom": "v", "x-custom": None},
        )
        assert "x-custom" not in resp.json()["seen"]


def test_present_headers_still_pass_through():
    with _echo_pool() as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = transport.request("GET", "/x", headers={"X-Keep": "v"})
        seen = resp.json()["seen"]
        assert seen["x-keep"] == "v"
        assert seen["x-dashscope-workspace"] == "ws-pool"


def test_none_strips_on_open_stream():
    with _echo_pool() as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = transport.open_stream(
            "GET",
            "/x",
            headers={"X-DashScope-WorkSpace": None},
        )
        try:
            assert "x-dashscope-workspace" not in resp.json()["seen"]
        finally:
            resp.close()


async def test_async_none_strips_client_default_header():
    def handler(request):
        return httpx.Response(200, json={"seen": dict(request.headers)})

    async with httpx.AsyncClient(
        headers={"X-DashScope-WorkSpace": "ws-pool"},
        transport=httpx.MockTransport(handler),
    ) as pool:
        transport = AsyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = await transport.request(
            "GET",
            "/x",
            headers={"X-DashScope-WorkSpace": None},
        )
        assert "x-dashscope-workspace" not in resp.json()["seen"]
        resp = await transport.open_stream(
            "GET",
            "/x",
            headers={"X-DashScope-WorkSpace": None},
        )
        try:
            assert "x-dashscope-workspace" not in resp.json()["seen"]
        finally:
            await resp.aclose()


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("override", ["option-id", None])
async def test_connection_error_id_matches_final_headers(
    use_async,
    stream,
    override,
):
    from dashscope.errors import APIConnectionError
    from dashscope.transport import RequestOptions

    ids = []

    def fail(req):
        ids.append(req.headers.get("x-dashscope-client-request-id"))
        raise httpx.ConnectError("offline", request=req)

    kwargs = {
        "headers": {"x-dashscope-client-request-id": "lower-priority-id"},
        "options": RequestOptions(
            extra_headers={"X-DashScope-Client-Request-Id": override},
        ),
    }
    backend = httpx.MockTransport(fail)
    with pytest.raises(APIConnectionError) as error:
        if use_async:
            async with httpx.AsyncClient(transport=backend) as pool:
                transport = AsyncTransport(
                    base_url="https://gw.test",
                    http_client=pool,
                    max_retries=0,
                )
                call = transport.open_stream if stream else transport.request
                await call("GET", "/test", **kwargs)
        else:
            with httpx.Client(transport=backend) as pool:
                transport = SyncTransport(
                    base_url="https://gw.test",
                    http_client=pool,
                    max_retries=0,
                )
                call = transport.open_stream if stream else transport.request
                call("GET", "/test", **kwargs)
    assert ids == [override]
    assert error.value.request_id == override
