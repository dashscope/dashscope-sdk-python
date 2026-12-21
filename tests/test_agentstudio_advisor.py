# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Advisor config, session capability, and event routing contracts."""

import inspect
import json
from collections import deque

import httpx
import pytest

from dashscope.agentstudio import AsyncClient as LegacyAsyncClient
from dashscope.agentstudio import Client as LegacyClient
from dashscope.applications.agentstudio import (
    ADVISOR_AGENT_NAME,
    AdvisorCapability,
    AdvisorConfig,
    AdvisorType,
    AsyncClient,
    Client,
    SessionCapabilities,
)
from dashscope.applications.agentstudio.types import (
    MultiAgentConfig,
    MultiAgentRosterEntry,
    parse_message,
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


def _agent_response(version=1, multiagent=None):
    payload = {
        "id": "agent_advisor_demo",
        "type": "agent",
        "version": version,
        "name": "coding-executor",
        "model": {"id": "qwen3.8-plus"},
        "request_id": "req-agent",
    }
    if multiagent is not None:
        payload["multiagent"] = multiagent
    return payload


def _session_response(multiagent=None, capabilities=None):
    agent = {
        "id": "agent_advisor_demo",
        "type": "agent",
        "version": 1,
        "name": "coding-executor",
        "model": {"id": "qwen3.8-plus"},
    }
    if multiagent is not None:
        agent["multiagent"] = multiagent
    payload = {
        "id": "sess_advisor_demo",
        "type": "session",
        "status": "idle",
        "agent": agent,
        "request_id": "req-session",
    }
    if capabilities is not None:
        payload["capabilities"] = capabilities
    return payload


def test_advisor_config_defaults_and_factory():
    cfg = AdvisorConfig(model="qwen3.8-max")
    assert cfg.type == AdvisorType.ENABLED
    assert cfg.model == "qwen3.8-max"
    assert cfg.to_dict() == {"type": "enabled", "model": "qwen3.8-max"}

    built = AdvisorConfig.enabled("qwen3.8-max")
    assert built == cfg
    assert ADVISOR_AGENT_NAME == "bailian.advisor"


def test_multiagent_config_advisor_three_state_serialization():
    # 1. Omitted advisor -> key absent (preserves existing advisor on update)
    omitted = MultiAgentConfig(agents=[])
    assert omitted.advisor is None
    assert "advisor" not in omitted.to_dict()
    assert omitted.to_dict() == {"type": "coordinator", "agents": []}

    # 2. Enabled advisor -> serialized object
    enabled = MultiAgentConfig(
        agents=[],
        advisor=AdvisorConfig.enabled("qwen3.8-max"),
    )
    assert isinstance(enabled.advisor, AdvisorConfig)
    assert enabled.to_dict() == {
        "type": "coordinator",
        "agents": [],
        "advisor": {"type": "enabled", "model": "qwen3.8-max"},
    }

    # 3. Explicit None -> emits "advisor": None (clears advisor on update)
    cleared = MultiAgentConfig(agents=[], advisor=None)
    assert cleared.advisor is None
    assert "advisor" in cleared.to_dict()
    assert cleared.to_dict() == {
        "type": "coordinator",
        "agents": [],
        "advisor": None,
    }


async def test_agent_create_advisor_only_and_combined(sdk):
    client, requests, responses = sdk
    responses.append(
        _agent_response(
            version=1,
            multiagent={
                "type": "coordinator",
                "agents": [],
                "advisor": {"type": "enabled", "model": "qwen3.8-max"},
            },
        ),
    )
    agent = await _resolve(
        client.agents.create(
            name="coding-executor",
            model="qwen3.8-plus",
            multiagent=MultiAgentConfig(
                agents=[],
                advisor=AdvisorConfig.enabled("qwen3.8-max"),
            ),
        ),
    )
    assert json.loads(requests[0].content)["multiagent"] == {
        "type": "coordinator",
        "agents": [],
        "advisor": {"type": "enabled", "model": "qwen3.8-max"},
    }
    assert isinstance(agent.multiagent, MultiAgentConfig)
    assert isinstance(agent.multiagent.advisor, AdvisorConfig)
    assert agent.multiagent.advisor.type == "enabled"
    assert agent.multiagent.advisor.model == "qwen3.8-max"

    # Combined roster + advisor
    responses.append(
        _agent_response(
            version=1,
            multiagent={
                "type": "coordinator",
                "agents": [
                    {"type": "agent", "id": "agent_worker", "version": 1},
                ],
                "advisor": {"type": "enabled", "model": "qwen3.8-max"},
            },
        ),
    )
    combined = await _resolve(
        client.agents.create(
            name="coding-executor",
            model="qwen3.8-plus",
            multiagent=MultiAgentConfig(
                agents=[MultiAgentRosterEntry(id="agent_worker", version=1)],
                advisor={"type": "enabled", "model": "qwen3.8-max"},
            ),
        ),
    )
    assert json.loads(requests[1].content)["multiagent"] == {
        "type": "coordinator",
        "agents": [{"type": "agent", "id": "agent_worker", "version": 1}],
        "advisor": {"type": "enabled", "model": "qwen3.8-max"},
    }
    assert len(combined.multiagent.agents) == 1
    assert combined.multiagent.advisor.model == "qwen3.8-max"


async def test_agent_update_advisor_preserve_replace_and_clear(sdk):
    client, requests, responses = sdk

    # Preserve advisor by omitting advisor key
    responses.append(
        _agent_response(
            version=2,
            multiagent={
                "type": "coordinator",
                "agents": [],
                "advisor": {"type": "enabled", "model": "qwen3.8-max"},
            },
        ),
    )
    await _resolve(
        client.agents.update(
            "agent_advisor_demo",
            version=1,
            name="coding-executor",
            multiagent=MultiAgentConfig(agents=[]),
        ),
    )
    body_preserve = json.loads(requests[0].content)
    assert body_preserve["multiagent"] == {"type": "coordinator", "agents": []}
    assert "advisor" not in body_preserve["multiagent"]

    # Clear advisor via MultiAgentConfig(advisor=None)
    responses.append(_agent_response(version=3, multiagent=None))
    cleared = await _resolve(
        client.agents.update(
            "agent_advisor_demo",
            version=2,
            name="coding-executor",
            multiagent=MultiAgentConfig(agents=[], advisor=None),
        ),
    )
    body_clear = json.loads(requests[1].content)
    assert "advisor" in body_clear["multiagent"]
    assert body_clear["multiagent"]["advisor"] is None
    assert cleared.multiagent is None

    # Clear advisor via raw dict
    responses.append(_agent_response(version=4, multiagent=None))
    await _resolve(
        client.agents.update(
            "agent_advisor_demo",
            version=3,
            name="coding-executor",
            multiagent={"type": "coordinator", "agents": [], "advisor": None},
        ),
    )
    body_clear_dict = json.loads(requests[2].content)
    assert "advisor" in body_clear_dict["multiagent"]
    assert body_clear_dict["multiagent"]["advisor"] is None

    # Read-modify-write: retrieve -> mutate agent.multiagent.advisor = None
    # -> update must emit explicit "advisor": null
    responses.append(
        _agent_response(
            version=4,
            multiagent={
                "type": "coordinator",
                "agents": [],
                "advisor": {"type": "enabled", "model": "qwen3.8-max"},
            },
        ),
    )
    responses.append(_agent_response(version=5, multiagent=None))
    retrieved = await _resolve(client.agents.retrieve("agent_advisor_demo"))
    assert retrieved.multiagent is not None
    assert retrieved.multiagent.advisor is not None
    retrieved.multiagent.advisor = None
    await _resolve(
        client.agents.update(
            "agent_advisor_demo",
            version=retrieved.version,
            name=retrieved.name,
            multiagent=retrieved.multiagent,
        ),
    )
    body_rmw = json.loads(requests[4].content)
    assert "advisor" in body_rmw["multiagent"]
    assert body_rmw["multiagent"]["advisor"] is None

    # Mutating advisor back to an AdvisorConfig clears the explicit-null flag
    retrieved.multiagent.advisor = AdvisorConfig.enabled("qwen3.8-max")
    assert retrieved.multiagent.to_dict()["advisor"] == {
        "type": "enabled",
        "model": "qwen3.8-max",
    }


async def test_session_capabilities_and_agent_advisor_snapshot(sdk):
    client, _, responses = sdk

    # Enabled session
    responses.append(
        _session_response(
            multiagent={
                "type": "coordinator",
                "agents": [],
                "advisor": {"type": "enabled", "model": "qwen3.8-max"},
            },
            capabilities={
                "advisor": {
                    "configured": True,
                    "enabled": True,
                    "reason": None,
                },
            },
        ),
    )
    sess = await _resolve(client.sessions.retrieve("sess_advisor_demo"))
    assert isinstance(sess.capabilities, SessionCapabilities)
    assert isinstance(sess.capabilities.advisor, AdvisorCapability)
    assert sess.capabilities.advisor.configured is True
    assert sess.capabilities.advisor.enabled is True
    assert sess.capabilities.advisor.reason is None
    assert sess.agent.multiagent.advisor.model == "qwen3.8-max"

    # Degraded session (invalid_declared)
    responses.append(
        _session_response(
            multiagent={"type": "coordinator", "agents": []},
            capabilities={
                "advisor": {
                    "configured": True,
                    "enabled": False,
                    "reason": "invalid_declared",
                },
                "future_cap": {"enabled": True},
            },
        ),
    )
    degraded = await _resolve(client.sessions.retrieve("sess_advisor_demo"))
    assert degraded.capabilities.advisor.configured is True
    assert degraded.capabilities.advisor.enabled is False
    assert degraded.capabilities.advisor.reason == "invalid_declared"
    assert degraded.capabilities.extra == {"future_cap": {"enabled": True}}
    assert degraded.agent.multiagent.advisor is None

    # Legacy session without capabilities
    responses.append(_session_response())
    plain = await _resolve(client.sessions.retrieve("sess_advisor_demo"))
    assert plain.capabilities is None
    assert "capabilities" not in plain.to_dict()


def test_thread_message_routing_includes_advisor_metadata():
    sent = parse_message(
        {
            "id": "evt_1",
            "type": "thread_message_sent",
            "role": "assistant",
            "content": [{"type": "text", "text": "Use option A."}],
            "metadata": {
                "advisor_call_id": "advcall_123",
                "to_session_thread_id": "th_main",
                "to_agent_name": "Coordinator",
            },
        },
    )
    assert sent.thread_message_routing == {
        "to_session_thread_id": "th_main",
        "to_agent_name": "Coordinator",
        "advisor_call_id": "advcall_123",
    }

    received = parse_message(
        {
            "id": "evt_2",
            "type": "thread_message_received",
            "role": "assistant",
            "content": [{"type": "text", "text": "Use option A."}],
            "metadata": {
                "advisor_call_id": "advcall_123",
                "from_session_thread_id": "th_advisor",
                "from_agent_name": ADVISOR_AGENT_NAME,
                "result_event_id": "evt_1",
            },
        },
    )
    assert received.thread_message_routing == {
        "from_session_thread_id": "th_advisor",
        "from_agent_name": "bailian.advisor",
        "advisor_call_id": "advcall_123",
        "result_event_id": "evt_1",
    }

    # Existing sub-agent routing without advisor keys remains unchanged
    regular = parse_message(
        {
            "id": "evt_3",
            "type": "thread_message_sent",
            "role": "assistant",
            "metadata": {
                "to_session_thread_id": "th_sub",
                "to_agent_name": "worker",
            },
        },
    )
    assert regular.thread_message_routing == {
        "to_session_thread_id": "th_sub",
        "to_agent_name": "worker",
    }
