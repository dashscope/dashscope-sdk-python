# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""OCR request shapes and native image-part rotation controls."""

import json
import runpy
from pathlib import Path

import httpx
import pytest

import dashscope
from dashscope.types.responses import OcrOptions

_NATIVE = "https://gateway.test/api/v1"
_COMPAT = "https://gateway.test/compatible-mode/v1"
_IMAGE = "https://assets.test/page.png"


def _native_handler(req):
    assert req.method == "POST"
    assert (
        str(req.url)
        == f"{_NATIVE}/services/aigc/multimodal-generation/generation"
    )
    body = json.loads(req.content)
    assert body["model"] == "qwen3.5-ocr"
    assert body["input"] == {
        "messages": [
            {
                "role": "user",
                "content": [{"image": _IMAGE, "enable_rotate": False}],
            },
        ],
    }
    assert body["parameters"]["ocr_options"] == {"task": "table_parsing"}
    return httpx.Response(
        200,
        json={
            "request_id": "req-ocr",
            "output": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": [{"text": "row, value"}],
                        },
                    },
                ],
            },
        },
    )


def test_native_ocr_example_and_explicit_false(monkeypatch, capsys):
    script = (
        Path(__file__).resolve().parents[1]
        / "examples/01_atomic_capabilities/multimodal_vision/ocr.py"
    )
    with httpx.Client(transport=httpx.MockTransport(_native_handler)) as pool:
        client = dashscope.Client(
            protocol="native",
            base_url=_NATIVE,
            api_key="test",
            http_client=pool,
        )
        monkeypatch.setattr(dashscope, "Client", lambda protocol: client)
        runpy.run_path(str(script))["main"](
            ["--image-url", _IMAGE, "--task", "table_parsing", "--no-rotate"],
        )
    assert capsys.readouterr().out == "row, value\n"


@pytest.mark.asyncio
async def test_native_async_ocr_preserves_rotation():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_native_handler),
    ) as pool:
        async with dashscope.AsyncClient(
            protocol="native",
            api_key="test",
            base_url=_NATIVE,
            http_client=pool,
        ) as client:
            reply = await client.multimodal.chat.create(
                model="qwen3.5-ocr",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "url": _IMAGE,
                                "enable_rotate": False,
                            },
                        ],
                    },
                ],
                parameters={"ocr_options": {"task": "table_parsing"}},
            )
    assert reply.output_text == "row, value"


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_non_native_chat_rejects_rotation_instead_of_dropping_it(protocol):
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: pytest.fail("unexpected request"),
        ),
    ) as pool:
        with dashscope.Client(
            protocol=protocol,
            api_key="test",
            base_url=_COMPAT,
            http_client=pool,
        ) as client:
            with pytest.raises(ValueError, match="enable_rotate requires"):
                client.multimodal.chat.create(
                    model="qwen3.5-ocr",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "url": _IMAGE,
                                    "enable_rotate": False,
                                },
                            ],
                        },
                    ],
                )


@pytest.mark.asyncio
async def test_ocr_responses_uses_top_level_typed_options():
    def handler(req):
        assert str(req.url) == f"{_COMPAT}/responses"
        body = json.loads(req.content)
        assert body["ocr_options"] == {"task": "document_parsing"}
        assert body["input"][0]["content"][0] == {
            "type": "input_image",
            "image_url": _IMAGE,
        }
        assert body["store"] is False
        return httpx.Response(
            200,
            json={
                "id": "resp-ocr",
                "output": [
                    {
                        "id": "msg-ocr",
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "recognized"},
                        ],
                    },
                ],
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        async with dashscope.AsyncClient(
            api_key="test",
            base_url=_COMPAT,
            http_client=pool,
        ) as client:
            result = await client.responses.create(
                model="qwen3.5-ocr",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": _IMAGE},
                        ],
                    },
                ],
                ocr_options=OcrOptions(task="document_parsing"),
                store=False,
            )
    assert result.output_text == "recognized"
