# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Mock HappyHorse examples and task contracts without model calls."""

import json
import runpy
from pathlib import Path

import httpx
import pytest

import dashscope
from dashscope.resources.videos import VideoJobs

_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "examples/01_atomic_capabilities/image_video_synthesis/happyhorse.py"
)
_BASE_URL = "https://gateway.test/api/v1"
_REF = "https://assets.test/reference.png"
_VIDEO = "https://assets.test/video.mp4"


def _pending():
    return httpx.Response(
        200,
        json={"output": {"task_id": "demo-task", "task_status": "PENDING"}},
    )


@pytest.mark.parametrize(
    "mode,model,assets,params",
    [
        (
            "text",
            "happyhorse-1.1-t2v",
            [],
            {"resolution": "720P", "ratio": "16:9", "duration": 5},
        ),
        (
            "reference",
            "happyhorse-1.1-r2v",
            [{"type": "reference_image", "url": _REF}],
            {"resolution": "720P", "ratio": "16:9", "duration": 5},
        ),
        (
            "edit",
            "happyhorse-1.0-video-edit",
            [
                {"type": "video", "url": _VIDEO},
                {"type": "reference_image", "url": _REF},
            ],
            {"resolution": "720P", "audio_setting": "origin"},
        ),
    ],
)
def test_example_submits_once_and_polls(
    monkeypatch,
    capsys,
    mode,
    model,
    assets,
    params,
):
    requests = []

    def handler(req):
        requests.append(req.method)
        if req.method == "POST":
            assert (
                req.url.path
                == "/api/v1/services/aigc/video-generation/video-synthesis"
            )
            assert req.headers["x-dashscope-async"] == "enable"
            body = json.loads(req.content)
            assert body == {
                "model": model,
                "input": {
                    "prompt": "demo",
                    **({"media": assets} if assets else {}),
                },
                "parameters": params,
            }
            return _pending()
        assert req.url.path == "/api/v1/tasks/demo-task"
        return httpx.Response(
            200,
            json={
                "output": {
                    "task_id": "demo-task",
                    "task_status": "SUCCEEDED",
                    "video_url": _VIDEO,
                },
            },
        )

    real_wait = VideoJobs.wait

    def wait_without_sleep(jobs, job, **kwargs):
        assert kwargs == {"poll_interval": 15, "max_interval": 15}
        return real_wait(jobs, job, _sleep=lambda _: None, **kwargs)

    monkeypatch.setattr(VideoJobs, "wait", wait_without_sleep)
    args = ["--mode", mode, "--prompt", "demo"]
    if mode != "text":
        args.extend(["--reference-image", _REF])
    if mode == "edit":
        args.extend(["--video-url", _VIDEO])
    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = dashscope.Client(
            base_url=_BASE_URL,
            api_key="fake",
            http_client=pool,
        )
        monkeypatch.setattr(dashscope, "Client", lambda: client)
        runpy.run_path(str(_SCRIPT))["main"](args)
    assert requests == ["POST", "GET"]
    assert capsys.readouterr().out.splitlines() == [
        "Task ID: demo-task",
        _VIDEO,
    ]


@pytest.mark.asyncio
async def test_async_edit_keeps_reference_order_and_audio_setting():
    assets = [
        {"type": "video", "url": _VIDEO},
        {"type": "reference_image", "url": _REF},
    ]

    def handler(req):
        assert req.url.path.endswith("/video-generation/video-synthesis")
        assert req.headers["x-dashscope-async"] == "enable"
        body = json.loads(req.content)
        assert body["input"]["media"] == assets
        assert body["parameters"] == {"audio_setting": "origin"}
        return _pending()

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        async with dashscope.AsyncClient(
            base_url=_BASE_URL,
            api_key="fake",
            http_client=pool,
        ) as client:
            job = await client.videos.jobs.create(
                model="happyhorse-1.0-video-edit",
                prompt="edit",
                media=assets,
                parameters={"audio_setting": "origin"},
            )
        assert job.task_id == "demo-task"


def test_invalid_asset_does_not_construct_client(monkeypatch):
    monkeypatch.setattr(
        dashscope,
        "Client",
        lambda: pytest.fail("unexpected client"),
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_SCRIPT))["main"](
            ["--mode", "edit", "--video-url", "file:///tmp/clip.mp4"],
        )
    assert exc.value.code == 2


def test_i2v_shorthand_submits_first_frame(monkeypatch, capsys):
    requests = []

    def handler(req):
        requests.append(req.method)
        if req.method == "POST":
            assert (
                req.url.path
                == "/api/v1/services/aigc/video-generation/video-synthesis"
            )
            assert req.headers["x-dashscope-async"] == "enable"
            body = json.loads(req.content)
            assert body == {
                "model": "happyhorse-1.1-i2v",
                "input": {
                    "prompt": "demo",
                    "media": [{"type": "first_frame", "url": _REF}],
                },
                "parameters": {
                    "resolution": "720P",
                    "ratio": "16:9",
                    "duration": 5,
                },
            }
            return _pending()
        assert req.url.path == "/api/v1/tasks/demo-task"
        return httpx.Response(
            200,
            json={
                "output": {
                    "task_id": "demo-task",
                    "task_status": "SUCCEEDED",
                    "video_url": _VIDEO,
                },
            },
        )

    real_wait = VideoJobs.wait

    def wait_without_sleep(jobs, job, **kwargs):
        return real_wait(jobs, job, _sleep=lambda _: None, **kwargs)

    monkeypatch.setattr(VideoJobs, "wait", wait_without_sleep)
    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = dashscope.Client(
            base_url=_BASE_URL,
            api_key="fake",
            http_client=pool,
        )
        monkeypatch.setattr(dashscope, "Client", lambda: client)
        runpy.run_path(str(_SCRIPT))["main"](
            ["--mode", "i2v", "--image-url", _REF, "--prompt", "demo"],
        )
    assert requests == ["POST", "GET"]
    assert capsys.readouterr().out.splitlines() == [
        "Task ID: demo-task",
        _VIDEO,
    ]


def test_i2v_requires_a_public_image_url(monkeypatch):
    monkeypatch.setattr(
        dashscope,
        "Client",
        lambda: pytest.fail("unexpected client"),
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_SCRIPT))["main"](
            ["--mode", "i2v", "--image-url", "file:///tmp/first.png"],
        )
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_SCRIPT))["main"](["--mode", "i2v"])
    assert exc.value.code == 2
