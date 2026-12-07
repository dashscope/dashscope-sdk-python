# -*- coding: utf-8 -*-
"""None-valued headers strip client-default and caller headers per request."""

import httpx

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
