# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Native research streams preserve output.message and its phase metadata."""

import json
import runpy
from pathlib import Path

import httpx
import pytest

import dashscope

_BASE = "https://gateway.test/api/v1"
_MESSAGES = [
    {"role": "user", "content": "Research storage systems"},
    {"role": "assistant", "content": "Which systems?"},
    {"role": "user", "content": "Object stores"},
]


def _research(req):
    assert req.method == "POST"
    assert str(req.url) == f"{_BASE}/services/aigc/text-generation/generation"
    assert req.headers["x-dashscope-sse"] == "enable"
    request = json.loads(req.content)
    assert request["input"]["messages"] == _MESSAGES
    assert request["model"] == "qwen-deep-research"
    assert request["parameters"]["incremental_output"] is True
    messages = [
        {
            "phase": "ResearchPlanning",
            "role": "assistant",
            "content": "",
            "status": "typing",
        },
        {
            "phase": "WebResearch",
            "role": "assistant",
            "content": "",
            "extra": {
                "deep_research": {"query": {"researchGoal": "object stores"}},
            },
        },
        {
            "phase": "answer",
            "role": "assistant",
            "content": "Result.",
            "status": "finished",
        },
    ]
    frames = [
        {
            "request_id": "req-research",
            "output": {"choices": None, "text": None, "message": message},
            "usage": {"input_tokens": 10, "output_tokens": index},
        }
        for index, message in enumerate(messages)
    ]
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
        + "data: [DONE]\n\n",
    )


def test_research_example_uses_one_explicit_turn(monkeypatch, capsys):
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/01_atomic_capabilities/text_generation/deep_research.py"
    )
    calls = []

    def handler(req):
        calls.append(req.method)
        return _research(req)

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = dashscope.Client(
            protocol="native",
            api_key="test",
            base_url=_BASE,
            http_client=pool,
        )
        monkeypatch.setattr(dashscope, "Client", lambda **_: client)
        runpy.run_path(str(path))["main"](
            [
                "--question",
                _MESSAGES[0]["content"],
                "--clarification",
                _MESSAGES[1]["content"],
                "--answer",
                _MESSAGES[2]["content"],
            ],
        )
    assert calls == ["POST"]
    out = capsys.readouterr().out
    assert "[ResearchPlanning]" in out and "[WebResearch]" in out
    assert out.endswith("Result.\n")


@pytest.mark.asyncio
async def test_async_research_yields_phase_metadata_and_answer():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_research),
    ) as pool:
        async with dashscope.AsyncClient(
            protocol="native",
            api_key="test",
            base_url=_BASE,
            http_client=pool,
            strict_validation=True,
        ) as client:
            stream = await client.chat.completions.create(
                model="qwen-deep-research",
                messages=_MESSAGES,
                stream=True,
                incremental_output=True,
            )
            try:
                chunks = [chunk async for chunk in stream]
            finally:
                await stream.aclose()
    assert [chunk.delta.phase for chunk in chunks] == [
        "ResearchPlanning",
        "WebResearch",
        "answer",
    ]
    assert (
        chunks[1].delta.extra["deep_research"]["query"]["researchGoal"]
        == "object stores"
    )
    assert chunks[-1].delta.content == "Result."
    assert chunks[-1].delta.status == "finished"
    assert chunks[-1].request_id == "req-research"
