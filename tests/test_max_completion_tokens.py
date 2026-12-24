# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""``max_completion_tokens`` -- the replacement for deprecated ``max_tokens``.

DashScope is deprecating ``max_tokens`` in favour of
``max_completion_tokens`` (the cap on generated tokens, thinking
included). The named parameter must reach each wire protocol, and
passing both spellings at once is a caller error.
"""

import json

import httpx
import pytest

from dashscope import AsyncClient, Client
from dashscope.protocols import (
    AnthropicProtocol,
    NativeProtocol,
    OpenAIProtocol,
)
from dashscope.protocols.anthropic import DEFAULT_MAX_TOKENS

BASE_URL = "https://api.test.local/api/v1"
_MESSAGES = [{"role": "user", "content": "Hello"}]


def _ok_response(request):
    return httpx.Response(
        200,
        json={
            "output": {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "ok",
                        },
                    },
                ],
            },
            "request_id": "req-mct",
        },
    )


def _capture_client(protocol, captured, **kwargs):
    def handler(request):
        captured["body"] = json.loads(request.content)
        captured["path"] = request.url.path
        return _ok_response(request)

    mock = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=mock, base_url=BASE_URL)
    return Client(
        api_key="sk-test",
        protocol=protocol,
        base_url=BASE_URL,
        http_client=http_client,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Protocol layer
# ---------------------------------------------------------------------------


def test_native_puts_max_completion_tokens_in_parameters():
    request = NativeProtocol().build_chat_request(
        model="qwen-plus",
        messages=_MESSAGES,
        max_completion_tokens=2048,
    )
    params = request.body["parameters"]
    assert params["max_completion_tokens"] == 2048
    assert "max_tokens" not in params


def test_openai_puts_max_completion_tokens_in_body_even_in_strict_mode():
    request = OpenAIProtocol(strict=True).build_chat_request(
        model="qwen-plus",
        messages=_MESSAGES,
        max_completion_tokens=2048,
    )
    assert request.body["max_completion_tokens"] == 2048
    assert "max_tokens" not in request.body


def test_anthropic_maps_max_completion_tokens_onto_wire_max_tokens():
    request = AnthropicProtocol().build_chat_request(
        model="claude-sonnet-4",
        messages=_MESSAGES,
        max_completion_tokens=1024,
    )
    # The Anthropic wire's max_tokens IS the completion cap.
    assert request.body["max_tokens"] == 1024


def test_anthropic_default_still_applies_when_neither_is_given():
    request = AnthropicProtocol().build_chat_request(
        model="claude-sonnet-4",
        messages=_MESSAGES,
    )
    assert request.body["max_tokens"] == DEFAULT_MAX_TOKENS


@pytest.mark.parametrize(
    "protocol",
    [NativeProtocol(), OpenAIProtocol(), AnthropicProtocol()],
    ids=["native", "openai", "anthropic"],
)
def test_passing_both_token_limits_raises(protocol):
    with pytest.raises(ValueError, match="max_completion_tokens"):
        protocol.build_chat_request(
            model="qwen-plus",
            messages=_MESSAGES,
            max_tokens=100,
            max_completion_tokens=200,
        )


@pytest.mark.parametrize(
    "protocol",
    [NativeProtocol(), OpenAIProtocol(), AnthropicProtocol()],
    ids=["native", "openai", "anthropic"],
)
@pytest.mark.parametrize(
    "named,hatch",
    [
        ({"max_tokens": 100}, {"max_completion_tokens": 200}),
        ({"max_completion_tokens": 200}, {"max_tokens": 100}),
        ({}, {"max_tokens": 100, "max_completion_tokens": 200}),
    ],
    ids=["named-old-hatch-new", "named-new-hatch-old", "hatch-both"],
)
def test_named_and_hatch_token_limits_conflict_raises(protocol, named, hatch):
    # The parameters escape hatch merges last; without this check a
    # named arg plus a hatch key would put two caps on one request.
    with pytest.raises(ValueError, match="max_completion_tokens"):
        protocol.build_chat_request(
            model="qwen-plus",
            messages=_MESSAGES,
            extra_parameters=hatch,
            **named,
        )


@pytest.mark.parametrize(
    "protocol",
    [NativeProtocol(), OpenAIProtocol(), AnthropicProtocol()],
    ids=["native", "openai", "anthropic"],
)
@pytest.mark.parametrize(
    "named,hatch",
    [
        ({"max_tokens": 100}, {"max_completion_tokens": None}),
        ({"max_completion_tokens": 200}, {"max_tokens": None}),
        ({}, {"max_tokens": None, "max_completion_tokens": None}),
    ],
    ids=[
        "named-old-hatch-new-none",
        "named-new-hatch-old-none",
        "hatch-both-none",
    ],
)
def test_none_valued_hatch_key_still_conflicts(protocol, named, hatch):
    # The hatch merges by KEY presence, so a None value still puts the
    # spelling on the wire; the conflict check must judge by key too.
    with pytest.raises(ValueError, match="max_completion_tokens"):
        protocol.build_chat_request(
            model="qwen-plus",
            messages=_MESSAGES,
            extra_parameters=hatch,
            **named,
        )


def test_anthropic_hatch_max_completion_tokens_maps_onto_wire_max_tokens():
    # The body always carries a max_tokens (default included), so a
    # hatch key of the new spelling must map onto it -- otherwise the
    # default cap silently wins and an unknown key rides along.
    hatch = {"max_completion_tokens": 200}
    request = AnthropicProtocol().build_chat_request(
        model="claude-sonnet-4",
        messages=_MESSAGES,
        extra_parameters=hatch,
    )
    assert request.body["max_tokens"] == 200
    assert "max_completion_tokens" not in request.body
    # Copy-first: the caller's dict is never mutated.
    assert hatch == {"max_completion_tokens": 200}


def test_same_key_hatch_override_still_wins():
    # Hatch-wins precedence for the SAME key is established semantics:
    # only one cap reaches the wire, so it is not a conflict.
    request = NativeProtocol().build_chat_request(
        model="qwen-plus",
        messages=_MESSAGES,
        max_tokens=100,
        extra_parameters={"max_tokens": 300},
    )
    params = request.body["parameters"]
    assert params["max_tokens"] == 300
    assert "max_completion_tokens" not in params


def test_anthropic_same_key_hatch_override_still_wins():
    # Hatch-wins for the SAME key on the mapped protocol: the hatch
    # value must land on the wire max_tokens, not the named one, and
    # no unknown key may ride along.
    request = AnthropicProtocol().build_chat_request(
        model="claude-sonnet-4",
        messages=_MESSAGES,
        max_completion_tokens=100,
        extra_parameters={"max_completion_tokens": 300},
    )
    assert request.body["max_tokens"] == 300
    assert "max_completion_tokens" not in request.body


@pytest.mark.parametrize(
    "protocol,container,key,absent",
    [
        (
            NativeProtocol(),
            "parameters",
            "max_completion_tokens",
            "max_tokens",
        ),
        (OpenAIProtocol(), None, "max_completion_tokens", "max_tokens"),
        (AnthropicProtocol(), None, "max_tokens", "max_completion_tokens"),
    ],
    ids=["native", "openai", "anthropic"],
)
def test_streaming_keeps_the_completion_cap(protocol, container, key, absent):
    # Streaming shares the non-streaming builder; the cap must survive
    # the stream flag on every wire.
    request = protocol.build_chat_request(
        model="qwen-plus",
        messages=_MESSAGES,
        stream=True,
        max_completion_tokens=2048,
    )
    caps = request.body[container] if container else request.body
    assert caps[key] == 2048
    assert absent not in caps


# ---------------------------------------------------------------------------
# Resource layer (sync + async, chat + multimodal)
# ---------------------------------------------------------------------------


def test_chat_create_forwards_max_completion_tokens_native():
    captured = {}
    client = _capture_client("native", captured)
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=_MESSAGES,
        max_completion_tokens=2048,
    )
    assert resp.output_text == "ok"
    params = captured["body"]["parameters"]
    assert params["max_completion_tokens"] == 2048
    assert "max_tokens" not in params


def test_chat_create_forwards_max_completion_tokens_openai():
    captured = {}
    client = _capture_client("openai", captured)
    client.chat.completions.create(
        model="qwen-plus",
        messages=_MESSAGES,
        max_completion_tokens=2048,
    )
    assert captured["body"]["max_completion_tokens"] == 2048
    assert "max_tokens" not in captured["body"]


def test_multimodal_chat_create_forwards_max_completion_tokens():
    captured = {}
    client = _capture_client("native", captured)
    client.multimodal.chat.create(
        model="qwen-vl-max",
        messages=_MESSAGES,
        max_completion_tokens=1024,
    )
    assert captured["path"].endswith("multimodal-generation/generation")
    params = captured["body"]["parameters"]
    assert params["max_completion_tokens"] == 1024
    assert "max_tokens" not in params


def test_chat_create_with_both_limits_raises_before_any_request():
    captured = {}
    client = _capture_client("native", captured)
    with pytest.raises(ValueError, match="max_completion_tokens"):
        client.chat.completions.create(
            model="qwen-plus",
            messages=_MESSAGES,
            max_tokens=100,
            max_completion_tokens=200,
        )
    assert "body" not in captured


def test_chat_create_named_plus_hatch_conflict_raises_before_any_request():
    captured = {}
    client = _capture_client("native", captured)
    with pytest.raises(ValueError, match="max_completion_tokens"):
        client.chat.completions.create(
            model="qwen-plus",
            messages=_MESSAGES,
            max_tokens=100,
            parameters={"max_completion_tokens": 200},
        )
    assert "body" not in captured


@pytest.mark.asyncio
async def test_async_chat_create_forwards_max_completion_tokens():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return _ok_response(request)

    mock = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=mock, base_url=BASE_URL)
    client = AsyncClient(
        api_key="sk-test",
        base_url=BASE_URL,
        http_client=http_client,
    )
    resp = await client.chat.completions.create(
        model="qwen-plus",
        messages=_MESSAGES,
        max_completion_tokens=2048,
    )
    assert resp.output_text == "ok"
    assert captured["body"]["parameters"]["max_completion_tokens"] == 2048
    await client.aclose()


@pytest.mark.asyncio
async def test_async_multimodal_chat_create_forwards_max_completion_tokens():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return _ok_response(request)

    mock = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=mock, base_url=BASE_URL)
    client = AsyncClient(
        api_key="sk-test",
        base_url=BASE_URL,
        http_client=http_client,
    )
    await client.multimodal.chat.create(
        model="qwen-vl-max",
        messages=_MESSAGES,
        max_completion_tokens=1024,
    )
    assert captured["body"]["parameters"]["max_completion_tokens"] == 1024
    await client.aclose()
