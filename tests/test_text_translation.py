# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Qwen-MT options belong at the top level of the compatible request."""

import json
import runpy
from pathlib import Path

import httpx
import pytest

import dashscope

_BASE = "https://gateway.test/compatible-mode/v1"
_OPTIONS = {
    "source_lang": "auto",
    "target_lang": "English",
    "terms": [{"source": "石墨烯", "target": "graphene"}],
}


def _translate(request):
    assert request.method == "POST"
    assert str(request.url) == f"{_BASE}/chat/completions"
    assert json.loads(request.content) == {
        "model": "qwen-mt-plus",
        "messages": [{"role": "user", "content": "石墨烯"}],
        "translation_options": _OPTIONS,
    }
    return httpx.Response(
        200,
        json={
            "id": "chat-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "graphene"},
                },
            ],
        },
    )


def test_text_translation_example(monkeypatch, capsys):
    script = (
        Path(__file__).resolve().parents[1]
        / "examples/01_atomic_capabilities/text_generation/translate_text.py"
    )
    with httpx.Client(transport=httpx.MockTransport(_translate)) as pool:
        client = dashscope.Client(
            protocol="openai",
            base_url=_BASE,
            api_key="test",
            http_client=pool,
        )

        def mount(protocol):
            assert protocol == "openai"
            return client

        monkeypatch.setattr(dashscope, "Client", mount)
        runpy.run_path(str(script))["main"](
            [
                "--text",
                "石墨烯",
                "--target-lang",
                "English",
                "--term",
                "石墨烯",
                "graphene",
            ],
        )
    assert capsys.readouterr().out == "graphene\n"


@pytest.mark.asyncio
async def test_async_text_translation_uses_same_contract():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_translate),
    ) as pool:
        async with dashscope.AsyncClient(
            protocol="openai",
            base_url=_BASE,
            api_key="test",
            http_client=pool,
        ) as client:
            result = await client.chat.completions.create(
                model="qwen-mt-plus",
                messages=[{"role": "user", "content": "石墨烯"}],
                extra_body={"translation_options": _OPTIONS},
            )
    assert result.output_text == "graphene"
