# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Verify recorded-media translation over the existing Chat SSE stack."""

import json
import runpy
from pathlib import Path

import httpx
import pytest

import dashscope
from dashscope.errors import APIStatusError

_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "examples/01_atomic_capabilities/audio/translate_media.py"
)
_BASE = "https://gateway.test/compatible-mode/v1"
_AUDIO = "https://assets.test/clip.wav"
_VIDEO = "https://assets.test/clip.mp4"


def _sse():
    frames = [
        {
            "id": "chat-demo",
            "choices": [{"index": 0, "delta": {"content": "Hello"}}],
        },
        {
            "id": "chat-demo",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "audio": {
                            "data": "AQI=",
                            "id": "clip",
                            "expires_at": 999,
                        },
                    },
                },
            ],
        },
        {
            "id": "chat-demo",
            "choices": [],
            "usage": {
                "prompt_tokens": 6,
                "completion_tokens": 2,
                "total_tokens": 8,
            },
        },
    ]
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
        + "data: [DONE]\n\n",
    )


def _assert_chat_request(req):
    assert str(req.url) == f"{_BASE}/chat/completions"
    assert req.method == "POST"
    assert req.headers["authorization"] == "Bearer fake"
    body = json.loads(req.content)
    assert (
        body["model"] == "qwen3-livetranslate-flash" and body["stream"] is True
    )
    assert body["stream_options"] == {"include_usage": True}
    assert body["modalities"] == ["text", "audio"]
    assert body["audio"] == {"voice": "Cherry", "format": "wav"}
    return body


def test_audio_example_runs_through_real_sdk(monkeypatch, capsys):
    response = _sse()

    def handler(req):
        body = _assert_chat_request(req)
        assert body["messages"] == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": _AUDIO, "format": "wav"},
                    },
                ],
            },
        ]
        assert body["translation_options"] == {"target_lang": "en"}
        return response

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = dashscope.Client(
            protocol="openai",
            base_url=_BASE,
            api_key="fake",
            http_client=pool,
        )
        monkeypatch.setattr(dashscope, "Client", lambda protocol: client)
        runpy.run_path(str(_SCRIPT))["main"](
            [
                "--audio-url",
                _AUDIO,
                "--target-lang",
                "en",
                "--voice",
                "Cherry",
            ],
        )
    assert capsys.readouterr().out.splitlines() == [
        "Hello",
        "Received 1 base64 audio chunks.",
    ]
    assert response.is_closed


@pytest.mark.asyncio
async def test_async_video_keeps_audio_deltas_and_final_usage():
    response = _sse()

    def handler(req):
        body = _assert_chat_request(req)
        assert body["messages"][0]["content"] == [
            {"type": "video_url", "video_url": {"url": _VIDEO}},
        ]
        assert body["translation_options"] == {
            "source_lang": "zh",
            "target_lang": "en",
        }
        return response

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        async with dashscope.AsyncClient(
            protocol="openai",
            base_url=_BASE,
            api_key="fake",
            http_client=pool,
        ) as client:
            stream = await client.chat.completions.create(
                model="qwen3-livetranslate-flash",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video_url",
                                "video_url": {"url": _VIDEO},
                            },
                        ],
                    },
                ],
                stream=True,
                extra_body={
                    "modalities": ["text", "audio"],
                    "audio": {"voice": "Cherry", "format": "wav"},
                    "translation_options": {
                        "source_lang": "zh",
                        "target_lang": "en",
                    },
                },
            )
            try:
                text, audio, usage = [chunk async for chunk in stream]
            finally:
                await stream.aclose()
    assert text.delta.content == "Hello"
    assert audio.delta.audio == {
        "data": "AQI=",
        "id": "clip",
        "expires_at": 999,
    }
    assert usage.choices == [] and usage.usage.total_tokens == 8
    assert response.is_closed


def test_example_does_not_replay_failed_request(monkeypatch):
    calls = []

    def handler(req):
        calls.append(req.method)
        return httpx.Response(
            503,
            headers={"retry-after": "0"},
            json={"error": {"message": "unavailable"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = dashscope.Client(
            protocol="openai",
            base_url=_BASE,
            api_key="fake",
            http_client=pool,
            max_retries=2,
        )
        monkeypatch.setattr(dashscope, "Client", lambda protocol: client)
        with pytest.raises(APIStatusError) as caught:
            runpy.run_path(str(_SCRIPT))["main"](
                ["--video-url", _VIDEO, "--target-lang", "en"],
            )
    assert caught.value.status_code == 503
    assert calls == ["POST"]


def test_local_input_is_rejected_before_constructing_client(monkeypatch):
    monkeypatch.setattr(
        dashscope,
        "Client",
        lambda **_: pytest.fail("unexpected client"),
    )
    with pytest.raises(SystemExit) as captured:
        runpy.run_path(str(_SCRIPT))["main"](
            ["--audio-url", "file:///tmp/clip.wav", "--target-lang", "en"],
        )
    assert captured.value.code == 2
