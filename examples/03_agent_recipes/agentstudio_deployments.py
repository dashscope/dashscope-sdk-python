# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 agent recipe: create and run a Managed Agent deployment.

Requires DASHSCOPE_API_KEY; DASHSCOPE_WORKSPACE selects the
AgentStudio workspace (defaults to trial). Optionally set
DASHSCOPE_GIT_URL and DASHSCOPE_GIT_TOKEN for a private repository.
Set DASHSCOPE_MEMORY_STORE_ID for a built-in memory store, or provide
both that ID and DASHSCOPE_MEMORY_ENTITY_ID for Bailian memory.
"""

import os

import dashscope
from dashscope.agentstudio import user_message


def main() -> None:
    workspace = os.environ.get("DASHSCOPE_WORKSPACE", "trial")
    resources = []
    git_url = os.getenv("DASHSCOPE_GIT_URL")
    if git_url:
        repository = {"type": "git_repository", "url": git_url}
        token = os.getenv("DASHSCOPE_GIT_TOKEN")
        if token:
            repository["authorization_token"] = token
        resources.append(repository)

    store_id = os.getenv("DASHSCOPE_MEMORY_STORE_ID")
    if store_id:
        memory = {"type": "memory_store", "memory_store_id": store_id}
        entity_id = os.getenv("DASHSCOPE_MEMORY_ENTITY_ID")
        if entity_id:
            memory.update(provider="agentstudio_memory", entity_id=entity_id)
        resources.append(memory)

    with dashscope.Client(workspace=workspace) as client:
        deployment = client.agentstudio.deployments.create(
            name="daily-summary",
            description="Generate a daily summary",
            agent={"id": "agent_xxx"},
            schedule={
                "type": "cron",
                "expression": "0 9 * * 1-5",
                "timezone": "Asia/Shanghai",
            },
            initial_events=[user_message("Summarize yesterday's orders")],
            resources=resources or None,
            sandbox={"enable_snapshot": True} if git_url else None,
            metadata={"biz": "summary"},
        )
        print("deployment:", deployment.id, deployment.status)

        run = client.agentstudio.deployments.run(deployment.id)
        print("run:", run.id, run.status)

        for item in client.agentstudio.deployments.list_runs(
            deployment.id,
            limit=20,
        ):
            print(item.id, item.trigger_source, item.status)


if __name__ == "__main__":
    main()
