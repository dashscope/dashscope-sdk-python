# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Manage Dynamic Workflows and bind a published version to an Agent.

Requires DASHSCOPE_API_KEY and DASHSCOPE_WORKSPACE (or client config).
DASHSCOPE_AGENTSTUDIO_URL optionally overrides the AgentStudio endpoint.
Agent Workflow tools initiate execution; this example manages definitions.
"""

from dashscope import Client
from dashscope.applications.agentstudio.constants import WorkflowPermissionType


def main() -> None:
    with Client() as client:
        studio = client.agentstudio
        workflow = studio.dynamic_workflows.create(
            name="echo-workflow",
            description="Echo the supplied value",
            script=(
                "export const meta={name:'echo-workflow'}; "
                "return {value:args.value};"
            ),
            input_schema={"type": "object"},
        )
        agent = None
        try:
            studio.dynamic_workflows.update(
                workflow.id,
                description="Script and schema stay unchanged",
            )
            studio.dynamic_workflows.update(
                workflow.id,
                description=None,
                input_schema=None,
            )
            latest = studio.dynamic_workflows.retrieve(workflow.id)
            fixed = studio.dynamic_workflows.retrieve_version(workflow.id, 1)
            print("latest:", latest.version, "fixed:", fixed.version)
            for item in studio.dynamic_workflows.list(
                limit=10,
                include_archived=False,
            ):
                print("workflow:", item.id, item.version)
            for item in studio.dynamic_workflows.list_versions(
                workflow.id,
                limit=10,
            ):
                print("published version:", item.version)
            agent = studio.agents.create(
                name="workflow-coordinator",
                model="qwen-plus",
                multiagent={
                    "type": "coordinator",
                    "agents": [],
                    "workflows": {
                        "type": WorkflowPermissionType.ENABLED,
                        "inline_agents": {
                            "type": WorkflowPermissionType.ENABLED,
                        },
                        "predefined_agents": [],
                    },
                    "reuse_workflows": {
                        "type": WorkflowPermissionType.ENABLED,
                        "workflows": [{"id": workflow.id, "version": 1}],
                    },
                },
            )
            print("agent:", agent.id, agent.version)
        finally:
            try:
                if agent is not None:
                    studio.agents.archive(agent.id)
            finally:
                archived = studio.dynamic_workflows.archive(workflow.id)
                print("archived:", archived.id, archived.archived)


if __name__ == "__main__":
    main()
