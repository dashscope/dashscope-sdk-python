# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for client.images and client.videos (M3 task 3.3)."""

# Mock handlers intentionally ignore the request argument.
# pylint: disable=unused-argument

from __future__ import annotations

import json

import httpx
import pytest

from dashscope import AsyncClient, Client
from dashscope.errors import APIStatusError

BASE_URL = "https://api.test.local/api/v1"
IMAGE_PATH = "/api/v1/services/aigc/text2image/image-synthesis"
VIDEO_PATH = "/api/v1/services/aigc/video-generation/video-synthesis"
MULTIMODAL_IMAGE_PATH = (
    "/api/v1/services/aigc/multimodal-generation/generation"
)
TASK_IMAGE_PATH = "/api/v1/services/aigc/image-generation/generation"


def _make_client(handler, **kwargs):
    mock = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=mock, base_url=BASE_URL)
    kwargs.setdefault("base_url", BASE_URL)
    return Client(api_key="sk-test", http_client=http_client, **kwargs)


def _make_async_client(handler, **kwargs):
    mock = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=mock, base_url=BASE_URL)
    kwargs.setdefault("base_url", BASE_URL)
    return AsyncClient(api_key="sk-test", http_client=http_client, **kwargs)


def _task_body(status, output_extra=None):
    output = {"task_id": "task-1", "task_status": status}
    output.update(output_extra or {})
    return {"request_id": "req-1", "output": output}


def _multimodal_image_body():
    """Sync multimodal-generation answer: choices instead of results."""
    return {
        "request_id": "req-1",
        "output": {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"image": "https://cdn.example.com/1.png"},
                        ],
                    },
                },
            ],
        },
        "usage": {"input_tokens": 10, "image_count": 1},
    }


def test_images_generate_submit_and_wait():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["path"] = request.url.path
            captured["header"] = request.headers.get("x-dashscope-async")
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(
            200,
            json=_task_body(
                "SUCCEEDED",
                {"results": [{"url": "https://cdn.example.com/1.png"}]},
            ),
        )

    client = _make_client(handler)
    job = client.images.generate(
        model="wanx2.1-t2i",
        prompt="a cat",
        negative_prompt="blurry",
        n=1,
        size="1024*1024",
    )
    assert captured["path"] == IMAGE_PATH
    assert captured["header"] == "enable"
    assert captured["body"] == {
        "model": "wanx2.1-t2i",
        "input": {"prompt": "a cat", "negative_prompt": "blurry"},
        "parameters": {"n": 1, "size": "1024*1024"},
    }
    assert job.succeeded is True
    assert isinstance(job.output, dict)
    assert job.output["results"][0]["url"] == "https://cdn.example.com/1.png"


def test_images_generate_wan26_uses_multimodal_endpoint():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["header"] = request.headers.get("x-dashscope-async")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_multimodal_image_body())

    client = _make_client(handler)
    job = client.images.generate(
        model="wan2.6-t2i",
        prompt="a cat",
        negative_prompt="blurry",
        n=1,
        size="1024x1024",
    )
    assert captured["path"] == MULTIMODAL_IMAGE_PATH
    # One-shot sync call: no async header, no polling.
    assert captured["header"] is None
    assert captured["body"] == {
        "model": "wan2.6-t2i",
        "input": {
            "messages": [
                {"role": "user", "content": [{"text": "a cat"}]},
            ],
        },
        "parameters": {
            "negative_prompt": "blurry",
            "n": 1,
            "size": "1024*1024",
        },
    }
    assert job.succeeded is True
    assert job.image_urls == ["https://cdn.example.com/1.png"]
    assert job.usage.image_count == 1


@pytest.mark.parametrize(
    "model",
    [
        "wan2.7-image",
        "wan2.7-image-pro",
        "kling-image",
        "vidu-image",
        "z-image",
    ],
)
def test_images_generate_multimodal_model_prefixes(model):
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["header"] = request.headers.get("x-dashscope-async")
        return httpx.Response(200, json=_multimodal_image_body())

    client = _make_client(handler)
    job = client.images.generate(model=model, prompt="a cat", n=1)
    assert captured["path"] == MULTIMODAL_IMAGE_PATH
    # One-shot sync call: no async header, no polling.
    assert captured["header"] is None
    assert job.succeeded is True
    assert job.image_urls == ["https://cdn.example.com/1.png"]


@pytest.mark.parametrize(
    "model",
    ["wan2.7-image", "kling-image", "vidu-image", "z-image"],
)
def test_images_jobs_multimodal_models_use_task_endpoint(model):
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["header"] = request.headers.get("x-dashscope-async")
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_client(handler)
    client.images.jobs.create(model=model, prompt="a cat")
    assert captured["path"] == TASK_IMAGE_PATH
    assert captured["header"] == "enable"


def test_images_jobs_create_allows_template_without_prompt():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_client(handler)
    client.images.jobs.create(
        model="wanx-poster-generation-v1",
        extra_input={
            "template_id": "poster-template",
            "params": {"title": "Spring sale"},
        },
    )
    assert captured["path"] == IMAGE_PATH
    assert captured["body"]["input"] == {
        "template_id": "poster-template",
        "params": {"title": "Spring sale"},
    }


@pytest.mark.asyncio
async def test_async_images_jobs_create_allows_template_without_prompt():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_async_client(handler)
    await client.images.jobs.create(
        model="wanx-poster-generation-v1",
        extra_input={
            "template_id": "poster-template",
            "params": {"title": "Spring sale"},
        },
    )
    assert captured["body"]["input"] == {
        "template_id": "poster-template",
        "params": {"title": "Spring sale"},
    }


def test_images_generate_wan26_image_reference_urls():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_multimodal_image_body())

    client = _make_client(handler)
    client.images.generate(
        model="wan2.6-image",
        prompt="combine the references",
        image_urls=[
            "https://example.com/a.png",
            "https://example.com/b.png",
        ],
    )
    content = captured["body"]["input"]["messages"][0]["content"]
    assert content == [
        {"text": "combine the references"},
        {"image": "https://example.com/a.png"},
        {"image": "https://example.com/b.png"},
    ]


def test_images_jobs_wan26_uses_image_generation_task_endpoint():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["path"] = request.url.path
            captured["header"] = request.headers.get("x-dashscope-async")
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(
            200,
            json=_task_body(
                "SUCCEEDED",
                {
                    "choices": [
                        {
                            "message": {
                                "content": [
                                    {"image": "https://cdn.example.com/1.png"},
                                ],
                            },
                        },
                    ],
                },
            ),
        )

    client = _make_client(handler)
    pending = client.images.jobs.create(model="wan2.6-t2i", prompt="a cat")
    assert captured["path"] == TASK_IMAGE_PATH
    assert captured["header"] == "enable"
    assert captured["body"]["input"] == {
        "messages": [{"role": "user", "content": [{"text": "a cat"}]}],
    }
    assert pending.status == "PENDING"

    final = client.images.jobs.wait("task-1", poll_interval=0.01)
    assert final.succeeded is True
    # choices-style task output is normalized into results/image_urls.
    assert final.image_urls == ["https://cdn.example.com/1.png"]


def test_images_size_accepts_x_separator():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_client(handler)
    client.images.jobs.create(
        model="wanx2.1-t2i",
        prompt="a cat",
        size="1024x1024",
    )
    assert captured["body"]["parameters"] == {"size": "1024*1024"}


def test_images_named_parameters_merge_and_win():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_client(handler)
    client.images.jobs.create(
        model="wanx2.1-t2i",
        prompt="a cat",
        seed=42,
        style="<anime>",
        prompt_extend=True,
        watermark=False,
        parameters={"seed": 1, "steps": 30},
    )
    # Named kwargs win over the ``parameters`` escape hatch.
    assert captured["body"]["parameters"] == {
        "seed": 42,
        "style": "<anime>",
        "prompt_extend": True,
        "watermark": False,
        "steps": 30,
    }


def test_images_function_goes_to_input():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_client(handler)
    client.images.jobs.create(
        model="wanx2.1-t2i",
        prompt="a cat",
        function="stylization_all",
        extra_input={"function": "stylization_local"},
    )
    # 1.x spells it inputs["function"]; the named kwarg wins over
    # the ``extra_input`` escape hatch.
    assert captured["body"]["input"]["function"] == "stylization_all"


def test_images_function_multimodal_goes_to_input():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_multimodal_image_body())

    client = _make_client(handler)
    client.images.generate(
        model="wan2.6-t2i",
        prompt="a cat",
        function="stylization_all",
        submit_timeout=1,
    )
    assert captured["body"]["input"]["function"] == "stylization_all"


def test_images_jobs_cancel_and_list():
    captured = []

    def handler(request):
        captured.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(200, json=_task_body("CANCELED"))
        return httpx.Response(
            200,
            json={
                "request_id": "req-1",
                "total": 1,
                "page_no": 1,
                "page_size": 10,
                "tasks": [{"task_id": "task-1", "task_status": "CANCELED"}],
            },
        )

    client = _make_client(handler)
    canceled = client.images.jobs.cancel("task-1")
    assert canceled.status == "CANCELED"
    result = client.images.jobs.list()
    assert result.total == 1
    assert result.tasks[0].task_id == "task-1"
    assert captured == [
        ("POST", "/api/v1/tasks/task-1/cancel"),
        ("GET", "/api/v1/tasks"),
    ]


def test_images_jobs_create_fetch_wait_roundtrip():
    statuses = iter(["PENDING", "RUNNING", "RUNNING", "SUCCEEDED"])

    def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json=_task_body(next(statuses)))
        return httpx.Response(
            200,
            json=_task_body(
                next(statuses),
                {"results": [{"url": "https://cdn.example.com/1.png"}]},
            ),
        )

    client = _make_client(handler)
    pending = client.images.jobs.create(model="wanx2.1-t2i", prompt="a cat")
    assert pending.status == "PENDING"
    assert pending.task_id == "task-1"

    snapshot = client.images.jobs.fetch("task-1")
    assert snapshot.status == "RUNNING"

    delays = []
    final = client.images.jobs.wait(
        "task-1",
        poll_interval=1.0,
        _sleep=delays.append,
    )
    assert final.succeeded is True
    assert delays == [1.0]


def test_videos_generate_with_prompt():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["path"] = request.url.path
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(
            200,
            json=_task_body(
                "SUCCEEDED",
                {"video_url": "https://cdn.example.com/v.mp4"},
            ),
        )

    client = _make_client(handler)
    job = client.videos.generate(
        model="wanx2.1-t2v",
        prompt="a running cat",
        parameters={"duration": 5},
    )
    assert captured["path"] == VIDEO_PATH
    assert captured["body"] == {
        "model": "wanx2.1-t2v",
        "input": {"prompt": "a running cat"},
        "parameters": {"duration": 5},
    }
    assert job.succeeded is True
    assert isinstance(job.output, dict)
    assert job.output["video_url"] == "https://cdn.example.com/v.mp4"


def test_videos_named_parameters_merge_and_win():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(200, json=_task_body("SUCCEEDED"))

    client = _make_client(handler)
    client.videos.generate(
        model="wanx2.1-t2v",
        prompt="a running cat",
        seed=7,
        size="1280*720",
        duration=10,
        resolution="1080P",
        ratio="16:9",
        prompt_extend=True,
        watermark=True,
        parameters={"duration": 5},
    )
    # Named kwargs win over the ``parameters`` escape hatch.
    assert captured["body"]["parameters"] == {
        "seed": 7,
        "size": "1280*720",
        "duration": 10,
        "resolution": "1080P",
        "ratio": "16:9",
        "prompt_extend": True,
        "watermark": True,
    }


def test_videos_function_goes_to_input():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_client(handler)
    client.videos.jobs.create(
        model="wanx2.1-t2v",
        prompt="a running cat",
        function="video_retalk",
    )
    # 1.x spells it inputs["function"] (video_synthesis.py:219).
    assert captured["body"]["input"]["function"] == "video_retalk"


def test_videos_require_prompt_or_image_url():
    client = _make_client(
        lambda request: httpx.Response(200, json=_task_body("PENDING")),
    )
    with pytest.raises(ValueError, match="prompt or image_url"):
        client.videos.jobs.create(model="wanx2.1-t2v")


def test_videos_legacy_extra_input_only_is_accepted():
    # ``extra_input`` is the escape hatch for fields the typed params do
    # not cover; a legacy model must accept it even without prompt/image_url.
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(200, json=_task_body("SUCCEEDED"))

    client = _make_client(handler)
    client.videos.generate(
        model="wanx2.1-t2v",
        extra_input={"img_url": "https://example.com/cat.png"},
    )
    assert captured["body"]["input"] == {
        "img_url": "https://example.com/cat.png",
    }


def test_videos_image_to_video_input():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(200, json=_task_body("SUCCEEDED"))

    client = _make_client(handler)
    client.videos.generate(
        model="wanx2.1-i2v",
        image_url="https://example.com/cat.png",
    )
    # The service spells this key "img_url"; the SDK does not.
    assert captured["body"]["input"] == {
        "img_url": "https://example.com/cat.png",
    }


def test_videos_generate_wan27_i2v_uses_media_protocol():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["path"] = request.url.path
            captured["header"] = request.headers.get("x-dashscope-async")
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(
            200,
            json=_task_body(
                "SUCCEEDED",
                {"video_url": "https://cdn.example.com/v.mp4"},
            ),
        )

    media = [
        {"type": "first_frame", "url": "https://example.com/first.png"},
        {"type": "driving_audio", "url": "https://example.com/rap.mp3"},
    ]
    client = _make_client(handler)
    job = client.videos.generate(
        # Dated variants route the same way (prefix match).
        model="wan2.7-i2v-2026-04-25",
        prompt="a rapper comes to life",
        media=media,
        parameters={"resolution": "720P", "duration": 10},
    )
    # Same service and async envelope; only the input shape is new.
    assert captured["path"] == VIDEO_PATH
    assert captured["header"] == "enable"
    assert captured["body"] == {
        "model": "wan2.7-i2v-2026-04-25",
        "input": {"prompt": "a rapper comes to life", "media": media},
        "parameters": {"resolution": "720P", "duration": 10},
    }
    assert job.succeeded is True
    assert job.video_url == "https://cdn.example.com/v.mp4"


def test_videos_wan27_i2v_image_url_becomes_first_frame():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(200, json=_task_body("SUCCEEDED"))

    client = _make_client(handler)
    client.videos.generate(
        model="wan2.7-i2v",
        image_url="https://example.com/cat.png",
        media=[{"type": "driving_audio", "url": "https://example.com/a.mp3"}],
    )
    # image_url is shorthand; it merges into the media list.
    assert captured["body"]["input"] == {
        "media": [
            {"type": "first_frame", "url": "https://example.com/cat.png"},
            {"type": "driving_audio", "url": "https://example.com/a.mp3"},
        ],
    }


def test_videos_wan27_i2v_requires_media():
    client = _make_client(
        lambda request: httpx.Response(200, json=_task_body("PENDING")),
    )
    with pytest.raises(ValueError, match="media or image_url"):
        client.videos.jobs.create(model="wan2.7-i2v", prompt="a cat")


def test_videos_wan27_i2v_image_url_conflicts_with_first_frame():
    client = _make_client(
        lambda request: httpx.Response(200, json=_task_body("PENDING")),
    )
    with pytest.raises(ValueError, match="first_frame"):
        client.videos.jobs.create(
            model="wan2.7-i2v",
            image_url="https://example.com/a.png",
            media=[
                {"type": "first_frame", "url": "https://example.com/b.png"},
            ],
        )


@pytest.mark.asyncio
async def test_async_images_generate():
    def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(
            200,
            json=_task_body(
                "SUCCEEDED",
                {"results": [{"url": "https://cdn.example.com/1.png"}]},
            ),
        )

    client = _make_async_client(handler)
    job = await client.images.generate(
        model="wanx2.1-t2i",
        prompt="a cat",
    )
    assert job.succeeded is True


@pytest.mark.asyncio
async def test_async_images_generate_wan26():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["header"] = request.headers.get("x-dashscope-async")
        return httpx.Response(200, json=_multimodal_image_body())

    client = _make_async_client(handler)
    job = await client.images.generate(
        model="wan2.6-t2i",
        prompt="a cat",
    )
    assert captured["path"] == MULTIMODAL_IMAGE_PATH
    assert captured["header"] is None
    assert job.succeeded is True
    assert job.image_urls == ["https://cdn.example.com/1.png"]


@pytest.mark.asyncio
async def test_async_videos_generate():
    def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(
            200,
            json=_task_body(
                "SUCCEEDED",
                {"video_url": "https://cdn.example.com/v.mp4"},
            ),
        )

    client = _make_async_client(handler)
    job = await client.videos.generate(
        model="wanx2.1-t2v",
        prompt="a running cat",
    )
    assert job.succeeded is True
    assert isinstance(job.output, dict)
    assert job.output["video_url"] == "https://cdn.example.com/v.mp4"


@pytest.mark.asyncio
async def test_async_videos_generate_wan27_i2v():
    captured = {}

    def handler(request):
        if request.method == "POST":
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=_task_body("PENDING"))
        return httpx.Response(
            200,
            json=_task_body(
                "SUCCEEDED",
                {"video_url": "https://cdn.example.com/v.mp4"},
            ),
        )

    client = _make_async_client(handler)
    job = await client.videos.generate(
        model="wan2.7-i2v",
        prompt="a running cat",
        media=[{"type": "first_frame", "url": "https://example.com/cat.png"}],
    )
    assert captured["body"]["input"] == {
        "prompt": "a running cat",
        "media": [
            {"type": "first_frame", "url": "https://example.com/cat.png"},
        ],
    }
    assert job.succeeded is True
    assert job.video_url == "https://cdn.example.com/v.mp4"


def test_image_jobs_create_uploads_with_the_per_call_api_key(monkeypatch):
    seen = {}

    def fake_upload(client, model, content, **kwargs):
        seen["client"] = client
        seen["api_key"] = kwargs.get("api_key")
        return True, "oss://bucket/ref.png", {}

    monkeypatch.setattr(
        "dashscope.resources._oss.check_and_upload_local",
        fake_upload,
    )
    captured = {}

    def handler(request):
        captured["auth"] = request.headers.get("Authorization")
        captured["oss"] = request.headers.get("X-DashScope-OssResourceResolve")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_task_body("PENDING"))

    client = _make_client(handler)
    client.images.jobs.create(
        model="wan2.6-image",
        prompt="a cat",
        image_urls=["/tmp/ref.png"],
        api_key="sk-override",
    )
    assert seen["api_key"] == "sk-override"
    assert seen["client"] is client
    assert captured["auth"] == "Bearer sk-override"
    assert captured["oss"] == "enable"
    content = captured["body"]["input"]["messages"][0]["content"]
    assert {"image": "oss://bucket/ref.png"} in content


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_qwen_and_vidu_image_contract(asynchronous):
    calls = []

    def handler(request):
        calls.append(
            (request.url.path, request.headers.get("X-DashScope-Async")),
        )
        if request.method == "GET":
            return httpx.Response(
                200,
                json=_task_body(
                    "SUCCEEDED",
                    _multimodal_image_body()["output"],
                ),
            )
        assert json.loads(request.content)["input"]["messages"] == [
            {
                "role": "user",
                "content": [
                    {"text": "edit"},
                    {"image": "https://cdn.test/ref.png"},
                ],
            },
        ]
        if request.url.path == MULTIMODAL_IMAGE_PATH:
            return httpx.Response(200, json=_multimodal_image_body())
        return httpx.Response(200, json=_task_body("PENDING"))

    client = (_make_async_client if asynchronous else _make_client)(handler)
    args = {"prompt": "edit", "image_urls": ["https://cdn.test/ref.png"]}
    submit = client.images.jobs.create(model="qwen-image-3.0-pro", **args)
    if asynchronous:
        submit = await submit
    assert submit.task_id == "task-1"
    for model in ("qwen-image-3.0-pro", "vidu/vidu-image_reference2image"):
        result = client.images.generate(
            model=model,
            poll_interval=0.001,
            **args,
        )
        if asynchronous:
            result = await result
        assert result.image_urls == ["https://cdn.example.com/1.png"]
    assert calls == [
        (TASK_IMAGE_PATH, "enable"),
        (MULTIMODAL_IMAGE_PATH, None),
        (TASK_IMAGE_PATH, "enable"),
        ("/api/v1/tasks/task-1", None),
    ]
    if asynchronous:
        await client.aclose()
    else:
        client.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_happyhorse_and_happywan_share_video_task_contract(asynchronous):
    calls = []

    def handler(request):
        assert request.url.host == "ws-test.ap-southeast-1.maas.aliyuncs.com"
        if request.method == "GET":
            return httpx.Response(
                200,
                json=_task_body(
                    "SUCCEEDED",
                    {"last_frame_url": "https://cdn.test/last.jpg"},
                ),
            )
        assert request.url.path == VIDEO_PATH
        assert request.headers["X-DashScope-Async"] == "enable"
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=_task_body("PENDING"))

    pool = (httpx.AsyncClient if asynchronous else httpx.Client)(
        transport=httpx.MockTransport(handler),
    )
    client = (AsyncClient if asynchronous else Client)(
        api_key="test",
        workspace="ws-test",
        region="ap-southeast-1",
        http_client=pool,
    )
    frame = "https://cdn.test/first.jpg"
    media = [
        {"type": "reference_video", "url": "https://cdn.test/ref.mp4"},
        {"type": "reference_audio", "url": "https://cdn.test/ref.wav"},
    ]
    for opts in (
        {"model": "happyhorse-1.0-i2v", "image_url": frame},
        {"model": "happyhorse-1.1-i2v-preview", "image_url": frame},
        {
            "model": "happyhorse-1.1-i2v",
            "media": [{"type": "first_frame", "url": frame}],
        },
        {
            "model": "happywan-prime",
            "media": media,
            "duration": -1,
            "parameters": {
                "return_last_frame": True,
                "output_format": "mp4",
                "reference_task_type": "reference",
            },
        },
        {"model": "happywan-prime-us", "prompt": "text only"},
        {"model": "happywan", "image_url": frame},
    ):
        result = client.videos.jobs.create(**opts)
        if asynchronous:
            result = await result
        assert result.task_id == "task-1"
    result = client.videos.jobs.fetch("task-1")
    if asynchronous:
        result = await result
    assert result.last_frame_url == "https://cdn.test/last.jpg"
    assert all(
        call["input"] == {"media": [{"type": "first_frame", "url": frame}]}
        for call in calls[:3]
    )
    assert calls[3]["input"]["media"] == media
    assert calls[3]["parameters"] == {
        "duration": -1,
        "return_last_frame": True,
        "output_format": "mp4",
        "reference_task_type": "reference",
    }
    assert calls[4]["input"] == {"prompt": "text only"}
    assert calls[5]["input"] == {
        "media": [{"type": "first_frame", "url": frame}],
    }
    if asynchronous:
        await pool.aclose()
    else:
        pool.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_legacy_video_routes_and_detection(asynchronous):
    photo, audio, video = [
        f"https://cdn.test/{name}"
        for name in ("ref.png", "ref.wav", "ref.mp4")
    ]
    submitted = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json=_task_body(
                    "SUCCEEDED",
                    {"results": {"video_url": video}},
                ),
            )
        body = json.loads(request.content)
        if body["model"].endswith("-detect"):
            assert (
                request.url.path
                == "/api/v1/services/aigc/image2video/face-detect"
            )
            assert "X-DashScope-Async" not in request.headers
            assert body["input"] == {"image_url": photo}
            return httpx.Response(
                200,
                json={
                    "output": {"check_pass": False},
                    "request_id": "req-face",
                },
            )
        assert (
            request.url.path
            == "/api/v1/services/aigc/image2video/video-synthesis"
        )
        assert request.headers["X-DashScope-Async"] == "enable"
        submitted.append(body["input"])
        return httpx.Response(200, json=_task_body("PENDING"))

    client = (_make_async_client if asynchronous else _make_client)(handler)
    for model in (
        "wan2.2-animate-move",
        "wan2.2-animate-mix",
        "wan2.2-s2v",
        "videoretalk",
    ):
        inputs = (
            {"video_url": video}
            if "animate" in model
            else {"audio_url": audio}
        )
        if model == "videoretalk":
            inputs["video_url"] = video
        job = client.videos.jobs.create(
            model=model,
            image_url=photo,
            extra_input=inputs,
            watermark=False if "animate" in model else None,
        )
        if asynchronous:
            job = await job
        assert job.task_id == "task-1"
    assert submitted == [
        {"image_url": photo, "video_url": video, "watermark": False},
        {"image_url": photo, "video_url": video, "watermark": False},
        {"image_url": photo, "audio_url": audio},
        {"ref_image_url": photo, "video_url": video, "audio_url": audio},
    ]
    job = client.videos.jobs.fetch("task-1")
    detected = client.videos.detect_face(photo)
    if asynchronous:
        job, detected = await job, await detected
    assert job.video_url == video
    assert detected.check_pass is False
    assert detected.request_id == "req-face"
    if asynchronous:
        await client.aclose()
    else:
        client.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_legacy_image_routes_and_result_variants(asynchronous):
    urls = ["https://cdn.test/reference.png"]
    result_url = "https://cdn.test/result.png"
    calls = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json=_task_body("SUCCEEDED", {"output_image_url": result_url}),
            )
        assert (
            request.url.path
            == "/api/v1/services/aigc/image2image/image-synthesis"
        )
        body = json.loads(request.content)
        calls.append((request.headers.get("X-DashScope-Async"), body["input"]))
        if "X-DashScope-Async" not in request.headers:
            return httpx.Response(
                200,
                json={"output": {"image_url": result_url}},
            )
        return httpx.Response(200, json=_task_body("PENDING"))

    client = (_make_async_client if asynchronous else _make_client)(handler)
    languages = {"source_lang": "en", "target_lang": "ja"}
    jobs = client.images.jobs
    for model, extras in (
        ("qwen-mt-image-2.0", {"extra_input": languages}),
        ("wan2.5-i2i-preview", {"prompt": "edit"}),
        (
            "wanx2.1-imageedit",
            {"function": "stylization_all", "prompt": "edit"},
        ),
        ("image-erase-completion", {"extra_input": {"mask_url": urls[0]}}),
    ):
        job = jobs.create(model=model, image_urls=urls, **extras)
        if asynchronous:
            job = await job
        assert job.task_id == "task-1"
    translated = client.images.generate(
        model="qwen-mt-image-2.0",
        image_urls=urls,
        extra_input=languages,
    )
    legacy_translation = client.images.generate(
        model="qwen-mt-image",
        image_urls=urls,
        extra_input=languages,
        poll_interval=0.001,
    )
    erased = jobs.fetch("task-1")
    if asynchronous:
        translated = await translated
        legacy_translation = await legacy_translation
        erased = await erased
    assert legacy_translation.succeeded
    assert legacy_translation.task_id == "task-1"
    assert translated.succeeded and not translated.task_id
    assert translated.image_urls == erased.image_urls == [result_url]
    assert calls == [
        ("enable", {"image_url": urls[0], **languages}),
        ("enable", {"images": urls, "prompt": "edit"}),
        (
            "enable",
            {
                "base_image_url": urls[0],
                "function": "stylization_all",
                "prompt": "edit",
            },
        ),
        ("enable", {"image_url": urls[0], "mask_url": urls[0]}),
        (None, {"image_url": urls[0], **languages}),
        ("enable", {"image_url": urls[0], **languages}),
    ]
    if asynchronous:
        await client.aclose()
    else:
        client.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("json_error", [False, True])
@pytest.mark.asyncio
async def test_sync_image_generation_preserves_http_error(
    asynchronous,
    json_error,
):
    def handler(request):
        assert request.url.path == MULTIMODAL_IMAGE_PATH
        headers = {"x-request-id": "req-unavailable"}
        if json_error:
            return httpx.Response(
                503,
                json={"message": "unavailable", "output": {}},
                headers=headers,
            )
        return httpx.Response(503, text="unavailable", headers=headers)

    factory = _make_async_client if asynchronous else _make_client
    client = factory(handler, max_retries=0, raise_on_error=False)
    job = client.images.generate(model="qwen-image-3.0-pro", prompt="test")
    if asynchronous:
        job = await job
    assert job.status_code == 503
    assert job.request_id == "req-unavailable"
    assert job.is_error
    assert not job.succeeded
    with pytest.raises(APIStatusError) as caught:
        result = client.with_options(raise_on_error=True).images.generate(
            model="qwen-image-3.0-pro",
            prompt="test",
        )
        if asynchronous:
            await result
    assert caught.value.status_code == 503
    if asynchronous:
        await client.aclose()
    else:
        client.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_wan3_and_vidu_use_distinct_media_types(asynchronous):
    first = "https://assets.test/first.png"
    tail = {"type": "last_frame", "url": "https://assets.test/last.png"}
    reference = {"type": "reference_image", "url": first}
    calls = []

    def handler(request):
        assert request.url.path == VIDEO_PATH
        assert request.headers["x-dashscope-async"] == "enable"
        calls.append(json.loads(request.content)["input"])
        return httpx.Response(200, json=_task_body("PENDING"))

    factory = _make_async_client if asynchronous else _make_client
    client = factory(handler)
    try:
        for kwargs in (
            {
                "model": "wan3.0-video-prime",
                "image_url": first,
                "media": [tail],
            },
            {"model": "vidu/viduq2-pro-fast_img2video", "image_url": first},
            {"model": "wan3.0-video", "prompt": "text only"},
            {
                "model": "wan3.0-video",
                "prompt": "use reference",
                "media": [reference],
            },
        ):
            job = client.videos.jobs.create(**kwargs)
            if asynchronous:
                job = await job
            assert job.task_id == "task-1"
        with pytest.raises(ValueError, match="duplicates an image media item"):
            job = client.videos.jobs.create(
                model="vidu/viduq2-pro-fast_img2video",
                image_url=first,
                media=[{"type": "image", "url": first}],
            )
            if asynchronous:
                await job
    finally:
        if asynchronous:
            await client.aclose()
        else:
            client.close()
    assert calls == [
        {"media": [{"type": "first_frame", "url": first}, tail]},
        {"media": [{"type": "image", "url": first}]},
        {"prompt": "text only"},
        {"prompt": "use reference", "media": [reference]},
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_pixverse_v6_video_input_contracts(asynchronous):
    first = "https://assets.test/first.png"
    last = {"type": "last_frame", "url": "https://assets.test/last.png"}
    image = {"type": "image_url", "url": first}
    other = {"type": "image_url", "url": "https://assets.test/second.png"}
    seen = []

    def handler(request):
        assert request.url.path == VIDEO_PATH
        assert request.headers["x-dashscope-async"] == "enable"
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_task_body("PENDING"))

    factory = _make_async_client if asynchronous else _make_client
    client = factory(handler)
    cases = [
        (
            "t2v",
            {"prompt": "Pan across a garden"},
            {"prompt": "Pan across a garden"},
        ),
        ("it2v", {"image_url": first}, {"media": [image]}),
        (
            "kf2v",
            {"image_url": first, "media": [last]},
            {"media": [{"type": "first_frame", "url": first}, last]},
        ),
        ("r2v", {"media": [image, other]}, {"media": [image, other]}),
    ]
    try:
        for mode, inputs, expected in cases:
            model = f"pixverse/pixverse-v6-{mode}"
            job = client.videos.jobs.create(model=model, **inputs)
            if asynchronous:
                job = await job
            assert job.task_id == "task-1"
            assert seen[-1]["model"] == model
            assert seen[-1]["input"] == expected
    finally:
        if asynchronous:
            await client.aclose()
        else:
            client.close()
    assert len(seen) == len(cases)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_early_wan_models_use_distinct_endpoints_and_input_fields(
    asynchronous,
):
    first = "https://assets.test/first.png"
    last = "https://assets.test/last.png"
    keyframes = {"first_frame_url": first, "last_frame_url": last}
    reference = {"reference_urls": [first, last]}
    vace = {"ref_images_url": [first, last]}
    keyframe_path = "/api/v1/services/aigc/image2video/video-synthesis"
    cases = {
        "wan2.1-kf2v-plus": (
            {"image_url": first, "extra_input": {"last_frame_url": last}},
            keyframe_path,
            keyframes,
        ),
        "wan2.2-kf2v-flash": (
            {"extra_input": keyframes},
            keyframe_path,
            keyframes,
        ),
        "wanx2.1-kf2v-plus": (
            {"extra_input": keyframes},
            keyframe_path,
            keyframes,
        ),
        "wan2.6-t2v": (
            {"prompt": "A garden"},
            VIDEO_PATH,
            {"prompt": "A garden"},
        ),
        "wan2.6-i2v-flash": (
            {"image_url": first},
            VIDEO_PATH,
            {"img_url": first},
        ),
        "wan2.6-r2v-flash": (
            {"extra_input": reference},
            VIDEO_PATH,
            reference,
        ),
        "wan2.1-vace-plus": (
            {"function": "image_reference", "extra_input": vace},
            VIDEO_PATH,
            {**vace, "function": "image_reference"},
        ),
    }
    seen = []

    def handler(req):
        body = json.loads(req.content)
        model = body["model"]
        seen.append(model)
        _, path, expected = cases[model]
        assert req.url.path == path
        assert req.headers["x-dashscope-async"] == "enable"
        assert body["input"] == expected
        return httpx.Response(200, json=_task_body("PENDING"))

    factory = _make_async_client if asynchronous else _make_client
    client = factory(handler)
    try:
        for model, (inputs, _, _) in cases.items():
            job = client.videos.jobs.create(model=model, **inputs)
            if asynchronous:
                job = await job
            assert job.task_id == "task-1"
    finally:
        if asynchronous:
            await client.aclose()
        else:
            client.close()
    assert seen == list(cases)
