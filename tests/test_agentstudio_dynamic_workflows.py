# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Dynamic Workflow contracts through real sync/async HTTP adapters."""

import inspect
import json
import runpy
from collections import deque
from pathlib import Path

import httpx
import pytest

from dashscope.agentstudio import AsyncClient as LegacyAsyncClient
from dashscope.agentstudio import Client as LegacyClient
from dashscope.applications.agentstudio import AsyncClient, Client
from dashscope.applications.agentstudio.constants import (
    DynamicWorkflowStatus,
    DynamicWorkflowType,
    WorkflowPermissionType,
)
from dashscope.applications.agentstudio.types import (
    MultiAgentConfig,
    ReuseWorkflowsConfig,
    WorkflowConfig,
    WorkflowInlineAgentsConfig,
    WorkflowResourceReference,
)


@pytest.fixture(
    params=[Client, AsyncClient, LegacyClient, LegacyAsyncClient],
    ids=["sync", "async", "legacy", "legacy-async"],
)
async def sdk(request):
    requests = []
    responses = deque()

    def handler(req):
        requests.append(req)
        return httpx.Response(200, json=responses.popleft())

    asynchronous = issubclass(request.param, AsyncClient)
    http_class = httpx.AsyncClient if asynchronous else httpx.Client
    pool = http_class(transport=httpx.MockTransport(handler))
    client = request.param(
        api_key="test-key",
        base_url="https://example.test/api/v1/agentstudio",
        http_client=pool,
        max_retries=0,
    )
    try:
        yield client, requests, responses
        assert not responses, "Not all expected HTTP calls were made"
    finally:
        if asynchronous:
            await client.aclose()
            await pool.aclose()
        else:
            client.close()
            pool.close()


async def _resolve(result):
    return await result if inspect.isawaitable(result) else result


def _workflow(version=1, archived=False):
    return {
        "id": "wf_test",
        "type": "dynamic_workflow",
        "name": "echo",
        "description": "Echo a value",
        "version": version,
        "status": "published",
        "archived": archived,
        "script": "return {value:args.value};",
        "input_schema": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
        },
        "request_id": "req-workflow",
    }


async def test_create_serialization_and_response_model(sdk):
    client, requests, responses = sdk
    responses.append(_workflow())
    workflow = await _resolve(
        client.dynamic_workflows.create(
            name="echo",
            script="return {value:args.value};",
            description="Echo a value",
            input_schema={"type": "object"},
        ),
    )
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/api/v1/agentstudio/dynamic_workflows"
    assert json.loads(requests[0].content) == {
        "name": "echo",
        "script": "return {value:args.value};",
        "description": "Echo a value",
        "input_schema": {"type": "object"},
    }
    assert workflow.id == "wf_test"
    assert workflow.type == DynamicWorkflowType.DYNAMIC_WORKFLOW
    assert workflow.status == DynamicWorkflowStatus.PUBLISHED
    assert workflow.version == 1 and workflow.archived is False
    assert workflow.script == "return {value:args.value};"
    assert workflow.input_schema["properties"]["value"] == {"type": "string"}
    assert workflow.request_id == "req-workflow"


async def test_create_omits_unspecified_optional_fields(sdk):
    client, requests, responses = sdk
    responses.append(_workflow())
    await _resolve(
        client.dynamic_workflows.create(name="echo", script="return {};"),
    )
    assert json.loads(requests[0].content) == {
        "name": "echo",
        "script": "return {};",
    }


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, {}),
        ({"description": "updated"}, {"description": "updated"}),
        ({"description": None}, {"description": None}),
        ({"input_schema": None}, {"input_schema": None}),
        (
            {"description": None, "input_schema": None},
            {"description": None, "input_schema": None},
        ),
        (
            {"description": "", "input_schema": {}},
            {"description": "", "input_schema": {}},
        ),
    ],
    ids=[
        "omitted",
        "partial",
        "clear-description",
        "clear-schema",
        "explicit-null",
        "empty",
    ],
)
async def test_update_preserves_omitted_null_and_empty_values(
    sdk,
    fields,
    expected,
):
    client, requests, responses = sdk
    responses.append(_workflow(version=2))
    updated = await _resolve(
        client.dynamic_workflows.update("wf_test", **fields),
    )
    assert requests[0].method == "POST"
    assert requests[0].url.path == (
        "/api/v1/agentstudio/dynamic_workflows/wf_test"
    )
    assert json.loads(requests[0].content) == expected
    assert updated.version == 2


async def test_list_pagination_preserves_filters_and_opaque_cursor(sdk):
    client, requests, responses = sdk
    responses.extend(
        [
            {
                "data": [_workflow(version=2)],
                "next_page": "next+/= cursor",
                "request_id": "req-page",
            },
            {"data": [_workflow()], "next_page": None},
        ],
    )
    page = await _resolve(
        client.dynamic_workflows.list(
            limit=1,
            page="first+/= cursor",
            include_archived=False,
        ),
    )
    assert requests[0].method == "GET"
    assert dict(requests[0].url.params) == {
        "limit": "1",
        "page": "first+/= cursor",
        "include_archived": "false",
    }
    assert page.request_id == "req-page"
    assert page.data[0].script == "return {value:args.value};"
    assert page.data[0].input_schema["type"] == "object"
    following = await _resolve(page.get_next())
    assert requests[1].url.path == requests[0].url.path
    assert dict(requests[1].url.params) == {
        "limit": "1",
        "page": "next+/= cursor",
        "include_archived": "false",
    }
    assert not following.has_next()
    assert await _resolve(following.get_next()) is None
    assert len(requests) == 2


async def test_versions_auto_paginate_without_definition_filters(sdk):
    client, requests, responses = sdk
    responses.extend(
        [
            {"data": [_workflow(version=2)], "next_page": "version+/= cursor"},
            {"data": [_workflow()], "next_page": None},
        ],
    )
    page = await _resolve(
        client.dynamic_workflows.list_versions("wf_test", limit=1),
    )
    versions = (
        [row.version async for row in page]
        if hasattr(page, "__aiter__")
        else [row.version for row in page]
    )
    assert versions == [2, 1]
    assert requests[0].url.path == (
        "/api/v1/agentstudio/dynamic_workflows/wf_test/versions"
    )
    assert dict(requests[0].url.params) == {"limit": "1"}
    assert dict(requests[1].url.params) == {
        "limit": "1",
        "page": "version+/= cursor",
    }


@pytest.mark.parametrize(
    "operation,args,method,suffix",
    [
        ("retrieve", ("wf_test",), "GET", "wf_test"),
        (
            "retrieve_version",
            ("wf_test", 3),
            "GET",
            "wf_test/versions/3",
        ),
        ("archive", ("wf_test",), "POST", "wf_test/archive"),
    ],
)
async def test_resource_and_archive_paths(
    sdk,
    operation,
    args,
    method,
    suffix,
):
    client, requests, responses = sdk
    responses.append(_workflow(version=3, archived=operation == "archive"))
    workflow = await _resolve(
        getattr(client.dynamic_workflows, operation)(*args),
    )
    assert requests[0].method == method
    assert requests[0].url.path == (
        "/api/v1/agentstudio/dynamic_workflows/" + suffix
    )
    assert not requests[0].content
    assert workflow.version == 3
    assert workflow.status == DynamicWorkflowStatus.PUBLISHED
    assert workflow.archived is (operation == "archive")


async def test_agent_workflow_configuration_serializes_and_hydrates(sdk):
    client, requests, responses = sdk
    expected = {
        "type": "coordinator",
        "agents": [],
        "workflows": {
            "type": "enabled",
            "inline_agents": {"type": "disabled"},
        },
        "reuse_workflows": {
            "type": "enabled",
            "workflows": [{"id": "wf_test", "version": 1}],
        },
    }
    responses.append(
        {
            "id": "agent_test",
            "version": 1,
            "multiagent": expected,
        },
    )
    agent = await _resolve(
        client.agents.create(
            name="workflow-agent",
            model="qwen-plus",
            multiagent=MultiAgentConfig(
                type="coordinator",
                agents=[],
                workflows=WorkflowConfig(
                    type=WorkflowPermissionType.ENABLED,
                    inline_agents=WorkflowInlineAgentsConfig(
                        type=WorkflowPermissionType.DISABLED,
                    ),
                ),
                reuse_workflows=ReuseWorkflowsConfig(
                    type=WorkflowPermissionType.ENABLED,
                    workflows=[
                        WorkflowResourceReference(
                            id="wf_test",
                            version=1,
                        ),
                    ],
                ),
            ),
        ),
    )
    assert json.loads(requests[0].content)["multiagent"] == expected
    assert isinstance(agent.multiagent.workflows, WorkflowConfig)
    assert agent.multiagent.workflows.inline_agents.type == "disabled"
    assert isinstance(
        agent.multiagent.reuse_workflows.workflows[0],
        WorkflowResourceReference,
    )
    assert agent.multiagent.reuse_workflows.workflows[0].id == "wf_test"
    assert agent.multiagent.reuse_workflows.workflows[0].version == 1


def test_dynamic_workflow_recipe_runs_through_mock_http(monkeypatch, capsys):
    from dashscope import Client as MountedClient

    requests = []

    def handler(request):
        requests.append(request)
        path = request.url.path
        if path.endswith("/agents") or path.endswith(
            "/agents/agent_test/archive",
        ):
            return httpx.Response(200, json={"id": "agent_test", "version": 1})
        workflow = _workflow(archived=path.endswith("/archive"))
        if request.method == "GET" and (
            path.endswith("/dynamic_workflows") or path.endswith("/versions")
        ):
            return httpx.Response(
                200,
                json={"data": [workflow], "next_page": None},
            )
        return httpx.Response(200, json=workflow)

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        client = MountedClient(
            api_key="test-key",
            workspace="ws_test",
            base_url="https://example.test/api/v1/agentstudio",
            http_client=pool,
        )
        monkeypatch.setattr("dashscope.Client", lambda: client)
        runpy.run_path(
            str(
                Path(__file__).resolve().parents[1]
                / "examples"
                / "03_agent_recipes"
                / "agentstudio_dynamic_workflows.py",
            ),
            run_name="__main__",
        )
    assert [request.method for request in requests] == [
        "POST",
        "POST",
        "POST",
        "GET",
        "GET",
        "GET",
        "GET",
        "POST",
        "POST",
        "POST",
    ]
    assert json.loads(requests[2].content) == {
        "description": None,
        "input_schema": None,
    }
    assert requests[-2].url.path.endswith("/agents/agent_test/archive")
    assert requests[-1].url.path.endswith("/dynamic_workflows/wf_test/archive")
    assert "archived: wf_test True" in capsys.readouterr().out
