# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Compatible-mode embedding wire contracts and native routing isolation."""

import inspect
import json
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
import pytest

from dashscope import AsyncClient, Client
from dashscope.errors import APIStatusError


async def _result(value):
    return await value if inspect.isawaitable(value) else value


@asynccontextmanager
async def _client(asynchronous, handler, **options):
    client_cls, pool_cls = (
        (AsyncClient, httpx.AsyncClient)
        if asynchronous
        else (Client, httpx.Client)
    )
    async with AsyncExitStack() as stack:
        enter = (
            stack.enter_async_context if asynchronous else stack.enter_context
        )
        pool = await _result(
            enter(
                pool_cls(
                    transport=httpx.MockTransport(handler),
                    follow_redirects=True,
                ),
            ),
        )
        yield await _result(
            enter(client_cls(api_key="fake-key", http_client=pool, **options)),
        )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("protocol", ["native", "anthropic"])
@pytest.mark.asyncio
async def test_compatible_routing_and_native_isolation(asynchronous, protocol):
    taken = []

    def handler(req):
        taken.append(req)
        if req.url.path.endswith("/text-embedding"):
            return httpx.Response(
                200,
                json={
                    "output": {
                        "embeddings": [{"text_index": 0, "embedding": [0.5]}],
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [0.5]}],
                "model": "text-embedding-v4",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
            headers={"x-request-id": "req-vector"},
        )

    async with _client(
        asynchronous,
        handler,
        workspace="ws-demo",
        region="ap-southeast-1",
        protocol=protocol,
    ) as client:
        compat = await _result(
            client.embeddings.create_openai(
                model="text-embedding-v4",
                input="hello",
                dimensions=512,
                encoding_format="float",
                api_key="fake-override",
            ),
        )
        native = await _result(
            client.embeddings.create(model="text-embedding-v4", input="hello"),
        )
    assert compat.data[0].embedding == native.embeddings[0].embedding == [0.5]
    assert compat.usage.prompt_tokens == 1
    assert compat.request_id == "req-vector"
    assert (
        str(taken[0].url) == "https://ws-demo.ap-southeast-1.maas.aliyuncs.com"
        "/compatible-mode/v1/embeddings"
    )
    assert taken[0].headers["Authorization"] == "Bearer fake-override"
    assert taken[0].headers["x-dashscope-sdk-client"].endswith("/embeddings2")
    assert json.loads(taken[0].content) == {
        "model": "text-embedding-v4",
        "input": "hello",
        "dimensions": 512,
        "encoding_format": "float",
    }
    assert taken[1].url.path.endswith(
        "/services/embeddings/text-embedding/text-embedding",
    )
    assert json.loads(taken[1].content)["input"] == {"texts": ["hello"]}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_explicit_gateway_preserves_wire_base64_and_raw(asynchronous):
    def handler(req):
        assert str(req.url) == "https://gateway.test/proxy/v1/embeddings"
        assert json.loads(req.content)["input"] == ["one", "two"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": "AAAAPw=="},
                    {"index": 1, "embedding": "AACAPw=="},
                ],
            },
        )

    async with _client(
        asynchronous,
        handler,
        base_url="https://gateway.test/proxy/v1",
        strict_validation=True,
    ) as client:
        create = client.embeddings.create_openai
        kwargs = {
            "model": "text-embedding-v4",
            "input": ["one", "two"],
            "encoding_format": "base64",
        }
        result = await _result(create(**kwargs))
        raw = await _result(create(**kwargs, raw=True))
        assert [item.embedding for item in result.data] == [
            "AAAAPw==",
            "AACAPw==",
        ]
        assert raw.json()["data"][0]["embedding"] == "AAAAPw=="


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("status", [200, 400, 307, 503])
@pytest.mark.asyncio
async def test_errors_preserve_status_without_following_redirects(
    asynchronous,
    status,
):
    urls = []

    def handler(req):
        urls.append(str(req.url))
        headers = {
            "x-request-id": "req-failure",
            "location": "https://other.test/redirect",
        }
        if status == 503:
            return httpx.Response(status, text="maintenance", headers=headers)
        return httpx.Response(
            status,
            json={
                "error": {"code": "InvalidParameter", "message": "bad input"},
            },
            headers=headers,
        )

    async with _client(
        asynchronous,
        handler,
        base_url="https://gateway.test/v1",
        max_retries=0,
        raise_on_error=False,
    ) as client:
        kwargs = {"model": "text-embedding-v4", "input": "text"}
        result = await _result(client.embeddings.create_openai(**kwargs))
        assert result.is_error and not result.data
        assert (
            result.status_code == status and result.request_id == "req-failure"
        )
        with pytest.raises(APIStatusError) as exc:
            strict = client.with_options(raise_on_error=True)
            await _result(strict.embeddings.create_openai(**kwargs))
        assert exc.value.status_code == status
    assert urls == ["https://gateway.test/v1/embeddings"] * 2


@pytest.mark.parametrize(
    "patch",
    [
        {"input": []},
        {"input": [1]},
        {"dimensions": True},
        {"encoding_format": "hex"},
    ],
)
def test_invalid_arguments_do_not_send(patch):
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: pytest.fail("unexpected request"),
        ),
    ) as pool:
        client = Client(
            api_key="fake-key",
            http_client=pool,
            base_url="https://gateway.test",
        )
        kwargs = {"model": "text-embedding-v4", "input": "text", **patch}
        with pytest.raises(ValueError):
            client.embeddings.create_openai(**kwargs)
