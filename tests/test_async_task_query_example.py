# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Mock guards for the unified read-only task query example."""

import runpy
from pathlib import Path

import httpx
import pytest

import dashscope
from dashscope.resources._jobs import Jobs

_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples/02_advanced_engineering/async_task_query.py"
)
_BASE_URL = "https://gateway.test/api/v1"


def _run(monkeypatch, args, handler):
    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = dashscope.Client(
            base_url=_BASE_URL,
            api_key="fake",
            http_client=pool,
        )
        monkeypatch.setattr(dashscope, "Client", lambda: client)
        return runpy.run_path(str(_PATH))["main"](args)


def _no_sleep(monkeypatch):
    real_wait = Jobs.wait

    def wait_without_sleep(jobs, job, **kwargs):
        return real_wait(jobs, job, _sleep=lambda _: None, **kwargs)

    monkeypatch.setattr(Jobs, "wait", wait_without_sleep)


def _page():
    return httpx.Response(
        200,
        json={
            "request_id": "req-1",
            "total": 1,
            "page_no": 1,
            "page_size": 10,
            "tasks": [{"task_id": "task-9", "task_status": "RUNNING"}],
        },
    )


def _snapshot(status):
    return httpx.Response(
        200,
        json={
            "request_id": "req-1",
            "output": {"task_id": "demo-task", "task_status": status},
        },
    )


def test_query_fetches_lists_and_waits(monkeypatch, capsys):
    seen = []
    statuses = iter(["PENDING", "RUNNING", "SUCCEEDED"])

    def handler(req):
        assert req.method == "GET"
        seen.append(req.url.path)
        if req.url.path == "/api/v1/tasks":
            assert req.url.params["status"] == "RUNNING"
            assert req.url.params["page_size"] == "10"
            return _page()
        assert req.url.path == "/api/v1/tasks/demo-task"
        return _snapshot(next(statuses))

    _no_sleep(monkeypatch)
    _run(monkeypatch, ["--task-id", "demo-task", "--wait"], handler)
    assert seen == [
        "/api/v1/tasks/demo-task",
        "/api/v1/tasks",
        "/api/v1/tasks/demo-task",
        "/api/v1/tasks/demo-task",
    ]
    assert capsys.readouterr().out.splitlines() == [
        "task demo-task: PENDING",
        "RUNNING tasks: 1",
        "  task-9: RUNNING",
        "final: SUCCEEDED",
    ]


def test_query_without_wait_reads_only(monkeypatch, capsys):
    seen = []

    def handler(req):
        assert req.method == "GET"
        seen.append(req.url.path)
        if req.url.path == "/api/v1/tasks":
            return _page()
        return _snapshot("SUCCEEDED")

    _run(monkeypatch, ["--task-id", "demo-task"], handler)
    assert seen == ["/api/v1/tasks/demo-task", "/api/v1/tasks"]
    assert capsys.readouterr().out.splitlines() == [
        "task demo-task: SUCCEEDED",
        "RUNNING tasks: 1",
        "  task-9: RUNNING",
    ]


def test_query_rejects_url_task_id(monkeypatch):
    monkeypatch.setattr(
        dashscope,
        "Client",
        lambda: pytest.fail("unexpected client"),
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_PATH))["main"](
            ["--task-id", "https://evil.test/x"],
        )
    assert exc.value.code == 2
