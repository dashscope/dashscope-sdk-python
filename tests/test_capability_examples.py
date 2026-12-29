# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Mock guards for the gap-closing capability examples (no model calls)."""

import json
import runpy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import dashscope
from dashscope.resources import _oss_upload
from dashscope.resources.images import ImageJobs
from dashscope.resources.videos import VideoJobs

_ROOT = (
    Path(__file__).resolve().parent.parent / "examples/01_atomic_capabilities"
)
_BASE_URL = "https://gateway.test/api/v1"
_IMG = "https://assets.test/ref.png"
_VIDEO = "https://assets.test/video.mp4"
_AUDIO = "https://assets.test/audio.wav"
_RESULT_IMG = "https://assets.test/result.png"
_RESULT_VIDEO = "https://assets.test/result.mp4"
_RESULT_AUDIO = "https://assets.test/generated.wav"


def _pending():
    return httpx.Response(
        200,
        json={"output": {"task_id": "demo-task", "task_status": "PENDING"}},
    )


def _succeeded(output_extra):
    return httpx.Response(
        200,
        json={
            "output": {
                "task_id": "demo-task",
                "task_status": "SUCCEEDED",
                **output_extra,
            },
        },
    )


def _run(monkeypatch, script, args, handler):
    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = dashscope.Client(
            base_url=_BASE_URL,
            api_key="fake",
            http_client=pool,
        )
        monkeypatch.setattr(dashscope, "Client", lambda: client)
        return runpy.run_path(str(script))["main"](args)


def _no_sleep(monkeypatch, cls):
    real_wait = cls.wait

    def wait_without_sleep(jobs, job, **kwargs):
        return real_wait(jobs, job, _sleep=lambda _: None, **kwargs)

    monkeypatch.setattr(cls, "wait", wait_without_sleep)


def _no_client(monkeypatch):
    monkeypatch.setattr(
        dashscope,
        "Client",
        lambda: pytest.fail("unexpected client"),
    )


# --- image_reference.py: Vidu official id, messages task contract ---


def test_image_reference_submits_messages_task(monkeypatch, capsys):
    requests = []

    def handler(req):
        requests.append(req.method)
        if req.method == "POST":
            assert (
                req.url.path
                == "/api/v1/services/aigc/image-generation/generation"
            )
            assert req.headers["x-dashscope-async"] == "enable"
            body = json.loads(req.content)
            assert body["model"] == "vidu/vidu-image_reference2image"
            message = body["input"]["messages"][0]
            assert message["role"] == "user"
            assert {"text": "demo"} in message["content"]
            assert {"image": _IMG} in message["content"]
            return _pending()
        assert req.url.path == "/api/v1/tasks/demo-task"
        return _succeeded({"results": [{"url": _RESULT_IMG}]})

    _no_sleep(monkeypatch, ImageJobs)
    _run(
        monkeypatch,
        _ROOT / "image_video_synthesis/image_reference.py",
        ["--image-url", _IMG, "--prompt", "demo"],
        handler,
    )
    assert requests == ["POST", "GET"]
    assert capsys.readouterr().out.splitlines() == [
        "Task ID: demo-task",
        _RESULT_IMG,
    ]


def test_image_reference_rejects_local_asset(monkeypatch):
    _no_client(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(
            str(_ROOT / "image_video_synthesis/image_reference.py"),
        )["main"](["--image-url", "file:///tmp/ref.png"])
    assert exc.value.code == 2


# --- video_i2v.py: image_url shorthand + optional last frame ---


@pytest.mark.parametrize("with_last_frame", [False, True])
def test_video_i2v_shorthand_and_last_frame(
    monkeypatch,
    capsys,
    with_last_frame,
):
    expected_media = [{"type": "first_frame", "url": _IMG}]
    args = ["--image-url", _IMG, "--prompt", "demo"]
    if with_last_frame:
        expected_media.append({"type": "last_frame", "url": _VIDEO})
        args.extend(["--last-frame", _VIDEO])

    def handler(req):
        if req.method == "POST":
            assert (
                req.url.path
                == "/api/v1/services/aigc/video-generation/video-synthesis"
            )
            body = json.loads(req.content)
            assert body["model"] == "wan2.7-i2v"
            assert body["input"]["media"] == expected_media
            return _pending()
        return _succeeded({"video_url": _RESULT_VIDEO})

    _no_sleep(monkeypatch, VideoJobs)
    _run(
        monkeypatch,
        _ROOT / "image_video_synthesis/video_i2v.py",
        args,
        handler,
    )
    assert capsys.readouterr().out.splitlines() == [
        "Task ID: demo-task",
        _RESULT_VIDEO,
    ]


# --- tts_generate.py: tts-next prompt audio generation ---


def test_tts_generate_contract(monkeypatch, capsys):
    def handler(req):
        assert req.url.path == "/api/v1/services/audio/tts/SpeechSynthesizer"
        assert "x-dashscope-sse" not in req.headers
        body = json.loads(req.content)
        assert body == {
            "model": "qwen-audio-3.1-tts-next",
            "input": {
                "text_prompt": "@voice1 demo",
                "references": [{"audio_url": _AUDIO}],
                "format": "wav",
                "channels": 2,
                "sample_rate": 48000,
            },
        }
        return httpx.Response(
            200,
            json={
                "output": {
                    "audio": {
                        "url": _RESULT_AUDIO,
                        "duration": 1.25,
                    },
                },
            },
        )

    _run(
        monkeypatch,
        _ROOT / "audio/tts_generate.py",
        [
            "--text-prompt",
            "@voice1 demo",
            "--reference-url",
            _AUDIO,
            "--channels",
            "2",
            "--sample-rate",
            "48000",
        ],
        handler,
    )
    assert capsys.readouterr().out.splitlines() == [
        f"audio url: {_RESULT_AUDIO}",
        "duration: 1.25",
    ]


def test_tts_generate_rejects_more_than_three_references(monkeypatch):
    _no_client(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_ROOT / "audio/tts_generate.py"))["main"](
            ["--text-prompt", "demo"] + ["--reference-url", _AUDIO] * 4,
        )
    assert exc.value.code == 2


# --- image_openai.py: compatible-mode generation and editing ---


@pytest.mark.parametrize("with_image", [False, True])
def test_image_openai_generation_and_edit(monkeypatch, capsys, with_image):
    args = ["--prompt", "demo"]
    if with_image:
        args.extend(["--image", _IMG])

    def handler(req):
        assert req.url.path == "/api/v1/images/generations"
        body = json.loads(req.content)
        assert body["model"] == "qwen-image-3.0-pro"
        assert body["prompt"] == "demo"
        assert body["response_format"] == "url"
        if with_image:
            assert body["image"] == _IMG
        else:
            assert "image" not in body
        return httpx.Response(
            200,
            json={"data": [{"url": _RESULT_IMG}]},
        )

    _run(
        monkeypatch,
        _ROOT / "image_video_synthesis/image_openai.py",
        args,
        handler,
    )
    assert capsys.readouterr().out.splitlines() == [_RESULT_IMG]


# --- embeddings_openai.py: compatible-mode embeddings ---


def test_embeddings_openai_contract(monkeypatch, capsys):
    def handler(req):
        assert req.url.path == "/api/v1/embeddings"
        body = json.loads(req.content)
        assert body == {
            "model": "text-embedding-v4",
            "input": ["杭州", "上海"],
            "dimensions": 1024,
            "encoding_format": "float",
        }
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [0.1] * 1024},
                    {"index": 1, "embedding": [0.2] * 1024},
                ],
            },
        )

    _run(
        monkeypatch,
        _ROOT / "embeddings/embeddings_openai.py",
        [
            "--text",
            "杭州",
            "--text",
            "上海",
            "--dimensions",
            "1024",
        ],
        handler,
    )
    assert capsys.readouterr().out.splitlines() == [
        "index=0, embedding dim=1024",
        "index=1, embedding dim=1024",
    ]


# --- image_edit.py: image2image editing route ---


def test_image_edit_contract(monkeypatch, capsys):
    def handler(req):
        if req.method == "POST":
            assert (
                req.url.path
                == "/api/v1/services/aigc/image2image/image-synthesis"
            )
            assert req.headers["x-dashscope-async"] == "enable"
            body = json.loads(req.content)
            assert body["model"] == "wanx2.1-imageedit"
            assert body["input"] == {
                "prompt": "demo",
                "function": "stylization_all",
                "base_image_url": _IMG,
            }
            return _pending()
        return _succeeded({"results": [{"url": _RESULT_IMG}]})

    _no_sleep(monkeypatch, ImageJobs)
    _run(
        monkeypatch,
        _ROOT / "image_video_synthesis/image_edit.py",
        ["--image-url", _IMG, "--prompt", "demo"],
        handler,
    )
    assert capsys.readouterr().out.splitlines() == [
        "Task ID: demo-task",
        _RESULT_IMG,
    ]


# --- video_humanoid.py: detect / s2v / retalk over image2video ---


def test_video_humanoid_detect(monkeypatch, capsys):
    def handler(req):
        assert req.url.path == "/api/v1/services/aigc/image2video/face-detect"
        assert "x-dashscope-async" not in req.headers
        body = json.loads(req.content)
        assert body["model"] == "wan2.2-s2v-detect"
        assert body["input"] == {"image_url": _IMG}
        return httpx.Response(200, json={"output": {"check_pass": True}})

    _run(
        monkeypatch,
        _ROOT / "image_video_synthesis/video_humanoid.py",
        ["--mode", "detect", "--image-url", _IMG],
        handler,
    )
    assert capsys.readouterr().out.splitlines() == ["check_pass: True"]


@pytest.mark.parametrize(
    "mode,model,extra_input,expected_input",
    [
        (
            "s2v",
            "wan2.2-s2v",
            {"audio_url": _AUDIO},
            {"image_url": _IMG, "audio_url": _AUDIO},
        ),
        (
            "retalk",
            "videoretalk",
            {"video_url": _VIDEO, "audio_url": _AUDIO},
            {
                "ref_image_url": _IMG,
                "video_url": _VIDEO,
                "audio_url": _AUDIO,
            },
        ),
    ],
)
def test_video_humanoid_tasks(
    monkeypatch,
    capsys,
    mode,
    model,
    extra_input,
    expected_input,
):
    def handler(req):
        if req.method == "POST":
            assert (
                req.url.path
                == "/api/v1/services/aigc/image2video/video-synthesis"
            )
            assert req.headers["x-dashscope-async"] == "enable"
            body = json.loads(req.content)
            assert body["model"] == model
            assert body["input"] == expected_input
            return _pending()
        return _succeeded({"video_url": _RESULT_VIDEO})

    args = ["--mode", mode, "--image-url", _IMG, "--audio-url", _AUDIO]
    if mode == "retalk":
        args.extend(["--video-url", _VIDEO])
    _no_sleep(monkeypatch, VideoJobs)
    _run(
        monkeypatch,
        _ROOT / "image_video_synthesis/video_humanoid.py",
        args,
        handler,
    )
    assert capsys.readouterr().out.splitlines() == [
        "Task ID: demo-task",
        _RESULT_VIDEO,
    ]


def test_video_humanoid_s2v_requires_audio(monkeypatch):
    _no_client(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(
            str(_ROOT / "image_video_synthesis/video_humanoid.py"),
        )["main"](["--mode", "s2v", "--image-url", _IMG])
    assert exc.value.code == 2


# --- upload_media.py: public temporary oss:// URL helper ---


_CERT = {
    "oss_access_key_id": "STS.access-key-id",
    "signature": "sig==",
    "policy": "pol==",
    "upload_dir": "upload/2026/abc",
    "x_oss_object_acl": "private",
    "x_oss_forbid_overwrite": "true",
    "upload_host": "https://oss-test.local",
}


def test_upload_media_prints_oss_url(monkeypatch, capsys, tmp_path):
    png = tmp_path / "cat.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    seen = []

    def handler(req):
        seen.append(req.url.path)
        assert req.url.path == "/api/v1/uploads"
        return httpx.Response(200, json={"request_id": "r-1", "data": _CERT})

    real_post = _oss_upload._post_to_oss

    def patched_post(
        upload_host,
        form,
        file_name,
        file_path,
        transport=None,
        user_agent=None,
    ):
        return real_post(
            upload_host,
            form,
            file_name,
            file_path,
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, text=""),
            ),
            user_agent=user_agent,
        )

    monkeypatch.setattr(_oss_upload, "_post_to_oss", patched_post)
    _run(
        monkeypatch,
        _ROOT / "image_video_synthesis/upload_media.py",
        ["--file", str(png)],
        handler,
    )
    assert seen == ["/api/v1/uploads"]
    out = capsys.readouterr().out.strip()
    assert out.startswith("oss://")


def test_upload_media_rejects_missing_file(monkeypatch, tmp_path):
    _no_client(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(
            str(_ROOT / "image_video_synthesis/upload_media.py"),
        )[
            "main"
        ](["--file", str(tmp_path / "absent.png")])
    assert exc.value.code == 2


# --- asr_tasks.py: transcription task listing and cancellation ---


def test_asr_tasks_lists_transcription_page(monkeypatch, capsys):
    def handler(req):
        assert req.method == "GET"
        assert req.url.path == "/api/v1/tasks"
        assert req.url.params["model_name"] == "paraformer-v2"
        assert req.url.params["page_no"] == "1"
        assert req.url.params["page_size"] == "10"
        return httpx.Response(
            200,
            json={
                "request_id": "req-1",
                "total": 11,
                "page_no": 1,
                "page_size": 10,
                "tasks": [
                    {"task_id": "task-9", "task_status": "SUCCEEDED"},
                ],
            },
        )

    _run(monkeypatch, _ROOT / "audio/asr_tasks.py", ["--list"], handler)
    assert capsys.readouterr().out.splitlines() == [
        "total: 11",
        "task-9: SUCCEEDED",
    ]


def test_asr_tasks_cancels_pending_task(monkeypatch, capsys):
    def handler(req):
        assert req.method == "POST"
        assert req.url.path == "/api/v1/tasks/demo-task/cancel"
        return httpx.Response(
            200,
            json={
                "request_id": "req-1",
                "output": {
                    "task_id": "demo-task",
                    "task_status": "CANCELED",
                },
            },
        )

    _run(
        monkeypatch,
        _ROOT / "audio/asr_tasks.py",
        ["--cancel", "demo-task"],
        handler,
    )
    assert capsys.readouterr().out.splitlines() == [
        "task demo-task: CANCELED",
    ]


def test_asr_tasks_rejects_url_task_id(monkeypatch):
    _no_client(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_ROOT / "audio/asr_tasks.py"))["main"](
            ["--cancel", "https://evil.test/x"],
        )
    assert exc.value.code == 2


# --- tingwu.py: offline submission uses the create alias ---


class _RecordingTingWu:
    def __init__(self):
        self.offline_calls = []

    def create(self, **kwargs):
        self.offline_calls.append(kwargs)
        return SimpleNamespace(is_error=False, output={"task_id": "tw-1"})

    def realtime(self, **kwargs):
        session = SimpleNamespace(
            send_audio_frame=lambda data: None,
            stop=lambda: None,
            events=lambda: iter(["demo-event"]),
        )
        return nullcontext(session)


def test_tingwu_example_uses_create_alias(monkeypatch, capsys):
    tingwu = _RecordingTingWu()
    client = SimpleNamespace(tingwu=tingwu)
    monkeypatch.setattr(dashscope, "Client", lambda: client)
    monkeypatch.setenv(
        "DASHSCOPE_DEMO_AUDIO",
        str(
            Path(__file__).resolve().parents[1] / "tests/data/asr_example.wav",
        ),
    )
    runpy.run_path(str(_ROOT / "audio/tingwu.py"), run_name="__main__")
    assert len(tingwu.offline_calls) == 1
    call = tingwu.offline_calls[0]
    assert call["model"] == "tingwu-automotive-service-inspection"
    assert call["input"]["fileUrl"] == "http://demo.com/test.mp3"
    out = capsys.readouterr().out
    assert "----- offline call -----" in out
    assert "{'task_id': 'tw-1'}" in out
