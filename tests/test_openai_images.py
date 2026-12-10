# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""OpenAI-compatible image generation/editing contracts (no live calls)."""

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
@pytest.mark.asyncio
async def test_flat_compatible_requests_keep_native_generation_separate(
    asynchronous,
):
    requests = []
    image = "https://assets.test/ref.png"

    def handler(req):
        requests.append(req)
        body = json.loads(req.content)
        if req.url.path.startswith("/api/v1/"):
            return httpx.Response(
                200,
                json={
                    "output": {
                        "choices": [
                            {"message": {"content": [{"image": image}]}},
                        ],
                    },
                },
            )
        if body.get("response_format") == "b64_json":
            return httpx.Response(
                200,
                json={
                    "created": 1,
                    "data": [{"b64_json": "aW1hZ2U="}],
                    "usage": {"image_count": 1},
                },
                headers={"x-request-id": "req-b64"},
            )
        return httpx.Response(
            200,
            json={"created": 2, "data": [{"url": image}]},
        )

    options = {
        "workspace": "ws-demo",
        "region": "ap-southeast-1",
        "protocol": "anthropic",
    }
    params = {"model": "qwen-image-3.0-pro", "prompt": "paint"}
    async with _client(asynchronous, handler, **options) as client:
        generated = await _result(
            client.images.generate_openai(**params, size="1024x1024", n=1),
        )
        edited = await _result(
            client.images.generate_openai(
                **params,
                image=[image, "data:image/png;base64,AAAA"],
                response_format="b64_json",
                extra_body={
                    "watermark": False,
                    "negative_prompt": "blur",
                    "model": "ignored",
                },
            ),
        )
        native = await _result(client.images.generate(**params))

    assert generated.created == 2 and generated.data[0].url == image
    assert edited.request_id == "req-b64"
    assert edited.data[0].url is None and edited.data[0].b64_json == "aW1hZ2U="
    assert edited.usage.image_count == 1
    assert native.image_urls == [image]
    paths = [r.url.path for r in requests]
    assert paths == ["/compatible-mode/v1/images/generations"] * 2 + [
        "/api/v1/services/aigc/multimodal-generation/generation",
    ]
    for req in requests[:2]:
        assert req.url.host == "ws-demo.ap-southeast-1.maas.aliyuncs.com"
        assert req.headers["Authorization"] == "Bearer fake-key"
        assert req.headers["x-dashscope-sdk-client"].endswith("/aigc2")
        assert "x-dashscope-async" not in req.headers
    assert json.loads(requests[0].content) == {
        **params,
        "size": "1024x1024",
        "n": 1,
    }
    assert json.loads(requests[1].content) == {
        **params,
        "image": [image, "data:image/png;base64,AAAA"],
        "response_format": "b64_json",
        "watermark": False,
        "negative_prompt": "blur",
    }
    assert json.loads(requests[2].content)["input"]["messages"][0][
        "content"
    ] == [{"text": "paint"}]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("status", [307, 503])
@pytest.mark.asyncio
async def test_raw_and_non_raising_calls_do_not_follow_or_retry(
    asynchronous,
    status,
):
    seen = []

    def handler(req):
        seen.append(str(req.url))
        return httpx.Response(
            status,
            json={"error": {"code": "Unavailable", "message": "unavailable"}},
            headers={
                "retry-after": "0",
                "location": "https://other.test",
                "x-request-id": "req-unavailable",
            },
        )

    async with _client(
        asynchronous,
        handler,
        base_url="https://gateway.test/v1",
        max_retries=2,
        raise_on_error=False,
    ) as client:
        params = {"model": "qwen-image-3.0-pro", "prompt": "paint"}
        result = await _result(client.images.generate_openai(**params))
        raw = await _result(client.images.generate_openai(**params, raw=True))
        assert result.is_error and result.status_code == status
        assert result.request_id == "req-unavailable" and not result.data
        assert (
            raw.status_code == status
            and raw.json()["error"]["code"] == "Unavailable"
        )
        strict = client.with_options(raise_on_error=True)
        with pytest.raises(APIStatusError) as caught:
            await _result(strict.images.generate_openai(**params))
        assert caught.value.status_code == status
    assert seen == ["https://gateway.test/v1/images/generations"] * 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"image": []},
        {"image": "file:///tmp/ref.png"},
        {"image": "https://user:fake@assets.test/ref.png"},
        {"extra_body": {"image": None}},
        {"n": True},
        {"response_format": "unknown"},
    ],
)
def test_invalid_input_rejected_without_io(overrides):
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: pytest.fail("unexpected request"),
        ),
    ) as pool:
        client = Client(
            api_key="fake-key",
            base_url="https://gateway.test",
            http_client=pool,
        )
        with pytest.raises(ValueError):
            client.images.generate_openai(
                model="qwen-image-3.0-pro",
                prompt="paint",
                **overrides,
            )
