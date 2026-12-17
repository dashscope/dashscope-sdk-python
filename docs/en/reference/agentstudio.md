---
description: "API reference for the AgentStudio sub-SDK: managed agents, sessions, deployments, memory and vaults."
---
# AgentStudio

`dashscope.applications.agentstudio` is the sub-SDK for the AgentStudio
managed-agent API: agents, sessions, events, environments, deployments,
memory, skills, vaults, security and webhooks. All resources are reached
through its own client:

```python
from dashscope.applications.agentstudio import Client
from dashscope.applications.agentstudio import user_message

client = Client(api_key="sk-xxx")
agent = client.agents.create(name="demo", model="qwen-plus")
session = client.sessions.create(agent=agent.id)
client.sessions.events.send(session.id, [user_message("Hello!")])
with client.sessions.events.stream(session.id) as stream:
    for event in stream:
        print(event.type)
        # session_status may also report running; stop only on a terminal state
        if event.session_status in ("idle", "terminated"):
            break
```

!!! note "Session status and text consumption"
    A `session_status` event may report `running` (still working) as well
    as terminal states such as `idle` / `terminated` — do not treat the
    first `session_status` as the end of the run. When you only need the
    text reply, use `stream.text_stream`: it yields the text of agent
    messages and stops automatically once the session reaches a terminal
    state. If the agent uses tools that require approval, the session
    pauses at `idle` with `stop_reason.type == "requires_action"`; submit
    the decision with `user_tool_approval_response` and the session
    resumes.

Every resource class has an async twin (`AsyncAgents`, `AsyncSessions`, ...)
used the same way through `AsyncClient`.

## Clients

::: dashscope.applications.agentstudio.Client

::: dashscope.applications.agentstudio.AsyncClient

## Agents & sessions

::: dashscope.applications.agentstudio.resources.agents.Agents

::: dashscope.applications.agentstudio.resources.agents.AsyncAgents

::: dashscope.applications.agentstudio.resources.sessions.Sessions

::: dashscope.applications.agentstudio.resources.sessions.AsyncSessions

::: dashscope.applications.agentstudio.resources.session_events.SessionEvents

::: dashscope.applications.agentstudio.resources.session_events.AsyncSessionEvents

## Session Inbox

Messages submitted while a turn is running wait as `next_turn` by default.
Use `client.sessions.inbox.list(session_id)` to read pending items plus the
terminal `steered` projection. Steering a waiting message guides it into the
currently running turn — it does not introduce a new turn or interrupt
model/tool execution.

To steer at send time instead of queue-then-steer, pass
`delivery=DeliveryMode.STEER` to `client.sessions.events.send(...)`; the
default `next_turn` (or simply omitting `delivery`) queues the message.

```python
inbox = client.sessions.inbox.list(session_id)
if inbox.items:
    result = client.sessions.inbox.steer(
        session_id,
        inbox.items[0].event_id,
    )
```

Use `edit(..., expected_version=...)` for optimistic-concurrency edits and
`cancel(...)` to withdraw a pending item. Async clients expose the same
methods on `client.sessions.inbox`.

::: dashscope.applications.agentstudio.resources.session_inbox.SessionInbox
::: dashscope.applications.agentstudio.resources.session_inbox.AsyncSessionInbox
::: dashscope.applications.agentstudio.InboxList
::: dashscope.applications.agentstudio.InboxItem
::: dashscope.applications.agentstudio.InboxPatchResult

::: dashscope.applications.agentstudio.resources.session_threads.SessionThreads

::: dashscope.applications.agentstudio.resources.session_threads.AsyncSessionThreads

::: dashscope.applications.agentstudio.resources.session_threads.SessionThreadEvents

::: dashscope.applications.agentstudio.resources.session_threads.AsyncSessionThreadEvents

::: dashscope.applications.agentstudio.resources.session_resources.SessionResources

::: dashscope.applications.agentstudio.resources.session_resources.AsyncSessionResources

## Dynamic Workflows

`client.dynamic_workflows` creates, retrieves, updates, lists and archives
published JavaScript Workflow definitions. Use `list_versions` and
`retrieve_version` to read fixed published versions. Creation and updates
publish automatically; execution is initiated by Agent Workflow tools.

Configure inline creation with `multiagent.workflows` and fixed-version
reuse with `multiagent.reuse_workflows` on Agent creation or update.
When updating an Agent with `multiagent`, send all `agents`, `workflows`,
and `reuse_workflows` fields you want to retain; new Sessions must use the
returned Agent version.

For `multiagent.advisor`, updates follow three-state semantics:

1. Omit `advisor` to preserve the existing Advisor configuration.
2. Pass `AdvisorConfig.enabled("<model_id>")` to enable or replace it.
3. Explicitly pass `advisor=None` (or assign `agent.multiagent.advisor = None`)
   to clear it.

```python
from dashscope.applications.agentstudio import AdvisorConfig
from dashscope.applications.agentstudio.types import MultiAgentConfig

# Retain existing agents/workflows/reuse_workflows from the current Agent.
# Note: passing agents=[] clears the existing sub-agent roster (use it only
# for Advisor-only agents).
existing = agent.multiagent
base = {
    "agents": existing.agents if existing else [],
    "workflows": existing.workflows if existing else None,
    "reuse_workflows": existing.reuse_workflows if existing else None,
}

# 1) Preserve existing advisor while updating other multiagent fields
client.agents.update(
    agent.id,
    version=agent.version,
    name=agent.name,
    multiagent=MultiAgentConfig(**base),
)

# 2) Enable or replace advisor
client.agents.update(
    agent.id,
    version=agent.version,
    name=agent.name,
    multiagent=MultiAgentConfig(
        **base,
        advisor=AdvisorConfig.enabled("qwen3.8-max"),
    ),
)

# 3) Explicitly clear advisor (or mutate existing.advisor = None)
client.agents.update(
    agent.id,
    version=agent.version,
    name=agent.name,
    multiagent=MultiAgentConfig(**base, advisor=None),
)
```

Workflow updates preserve omitted fields. Pass `description=None` to clear
the description or `input_schema=None` (or `{}`) to clear input constraints.
An empty update does not publish a new version. Archived definitions remain
readable, including their published versions. `list` accepts `limit`, `page`
and `include_archived`; `list_versions` accepts `limit` and `page`. Both
return auto-paginating cursor pages. `AsyncClient.dynamic_workflows`
provides the same operations asynchronously.

See the [Dynamic Workflow recipe](../guides/recipes.md#dynamic-workflows)
for a runnable lifecycle example and an Agent fixed-version binding example.

::: dashscope.applications.agentstudio.resources.dynamic_workflows.DynamicWorkflows

::: dashscope.applications.agentstudio.resources.dynamic_workflows.AsyncDynamicWorkflows

## Environments & deployments

::: dashscope.applications.agentstudio.resources.environments.Environments

::: dashscope.applications.agentstudio.resources.environments.AsyncEnvironments

::: dashscope.applications.agentstudio.resources.deployments.Deployments

::: dashscope.applications.agentstudio.resources.deployments.AsyncDeployments

::: dashscope.applications.agentstudio.resources.deployments.DeploymentRuns

::: dashscope.applications.agentstudio.resources.deployments.AsyncDeploymentRuns

## Files

::: dashscope.applications.agentstudio.resources.files.Files

::: dashscope.applications.agentstudio.resources.files.AsyncFiles

::: dashscope.applications.agentstudio.resources.files.FileContent

## Memory

::: dashscope.applications.agentstudio.resources.memory_stores.MemoryStores

::: dashscope.applications.agentstudio.resources.memory_stores.AsyncMemoryStores

::: dashscope.applications.agentstudio.resources.memory_stores.Memories

::: dashscope.applications.agentstudio.resources.memory_stores.AsyncMemories

::: dashscope.applications.agentstudio.resources.memory_stores.MemoryVersions

::: dashscope.applications.agentstudio.resources.memory_stores.AsyncMemoryVersions

## Skills

::: dashscope.applications.agentstudio.resources.skills.Skills

::: dashscope.applications.agentstudio.resources.skills.AsyncSkills

::: dashscope.applications.agentstudio.resources.skills.SkillVersions

::: dashscope.applications.agentstudio.resources.skills.AsyncSkillVersions

## Vaults & credentials

::: dashscope.applications.agentstudio.resources.vaults.Vaults

::: dashscope.applications.agentstudio.resources.vaults.AsyncVaults

::: dashscope.applications.agentstudio.resources.vaults.Credentials

::: dashscope.applications.agentstudio.resources.vaults.AsyncCredentials

## Security & webhooks

::: dashscope.applications.agentstudio.resources.security.Security

::: dashscope.applications.agentstudio.resources.security.AsyncSecurity

::: dashscope.applications.agentstudio.resources.webhook_endpoints.WebhookEndpoints

::: dashscope.applications.agentstudio.resources.webhook_endpoints.AsyncWebhookEndpoints

## Usage

`client.usage` — workspace, agent and session usage summaries and trends.

::: dashscope.applications.agentstudio.resources.usage.Usage

::: dashscope.applications.agentstudio.resources.usage.AsyncUsage

## Client event helpers

::: dashscope.applications.agentstudio.user_message

::: dashscope.applications.agentstudio.user_interrupt

::: dashscope.applications.agentstudio.user_tool_result

::: dashscope.applications.agentstudio.user_custom_tool_result

::: dashscope.applications.agentstudio.user_tool_approval_response

::: dashscope.applications.agentstudio.user_define_outcome

## Core types

::: dashscope.applications.agentstudio.Message

::: dashscope.applications.agentstudio.ServerEvent

::: dashscope.applications.agentstudio.SessionResource

::: dashscope.applications.agentstudio.StopReason

::: dashscope.applications.agentstudio.Memory

::: dashscope.applications.agentstudio.MemoryStore

::: dashscope.applications.agentstudio.MemoryVersion

::: dashscope.applications.agentstudio.PermissionPolicy

::: dashscope.applications.agentstudio.SecurityAlert

::: dashscope.applications.agentstudio.SecurityAlertList

::: dashscope.applications.agentstudio.SecurityOverview

## Request parameter types

::: dashscope.applications.agentstudio.AgentCreateParams

::: dashscope.applications.agentstudio.AgentUpdateParams

::: dashscope.applications.agentstudio.SessionCreateParams

::: dashscope.applications.agentstudio.SessionUpdateParams

::: dashscope.applications.agentstudio.SessionEventSendParams

::: dashscope.applications.agentstudio.EnvironmentCreateParams

::: dashscope.applications.agentstudio.EnvironmentUpdateParams

::: dashscope.applications.agentstudio.DeploymentCreateParams

::: dashscope.applications.agentstudio.DeploymentUpdateParams

::: dashscope.applications.agentstudio.WebhookEndpointCreateParams

::: dashscope.applications.agentstudio.WebhookEndpointUpdateParams

::: dashscope.applications.agentstudio.WebhookEventListParams

## Constants & enums

::: dashscope.applications.agentstudio.SessionStatus

::: dashscope.applications.agentstudio.SSEEventType

::: dashscope.applications.agentstudio.StopReasonType

::: dashscope.applications.agentstudio.PermissionPolicyType

::: dashscope.applications.agentstudio.WebhookStatus

::: dashscope.applications.agentstudio.WebhookEventType

::: dashscope.applications.agentstudio.WebhookDeliveryStatus

::: dashscope.applications.agentstudio.WebhookDisabledReason

## Pagination, transport & exceptions

::: dashscope.applications.agentstudio.CursorPage

::: dashscope.applications.agentstudio.AsyncCursorPage

::: dashscope.applications.agentstudio.RequestOptions

::: dashscope.applications.agentstudio.APIResponse

::: dashscope.applications.agentstudio.AgentStudioError

::: dashscope.applications.agentstudio.APIConnectionError

::: dashscope.applications.agentstudio.APITimeoutError

::: dashscope.applications.agentstudio.APIStatusError

::: dashscope.applications.agentstudio.AuthenticationError

::: dashscope.applications.agentstudio.PermissionDeniedError

::: dashscope.applications.agentstudio.NotFoundError

::: dashscope.applications.agentstudio.ConflictError

::: dashscope.applications.agentstudio.InvalidRequestError

::: dashscope.applications.agentstudio.RateLimitError

::: dashscope.applications.agentstudio.OverloadedError

::: dashscope.applications.agentstudio.InternalServerError

::: dashscope.applications.agentstudio.StreamError

::: dashscope.applications.agentstudio.StreamClosedError

## Sandbox

Use `client.sandbox` on an AgentStudio client, or create `SandboxClient` /
`AsyncSandboxClient` directly, to manage templates, instances, files, managed
Harness Agents and native Web UI previews.

### Clients

::: dashscope.applications.agentstudio.sandbox.client.SandboxClient

::: dashscope.applications.agentstudio.sandbox.client.AsyncSandboxClient


### Exceptions

::: dashscope.applications.agentstudio.sandbox.exceptions.SandboxAPIError

::: dashscope.applications.agentstudio.sandbox.exceptions.SandboxWaitTimeoutError


### Models and requests

::: dashscope.applications.agentstudio.sandbox.models.OfficialImage

::: dashscope.applications.agentstudio.sandbox.models.ModelConfig

::: dashscope.applications.agentstudio.sandbox.models.LaunchRequest

::: dashscope.applications.agentstudio.sandbox.models.Compute

::: dashscope.applications.agentstudio.sandbox.models.FileMount

::: dashscope.applications.agentstudio.sandbox.models.TemplateCreateRequest

::: dashscope.applications.agentstudio.sandbox.models.TemplateUpdateRequest

::: dashscope.applications.agentstudio.sandbox.models.SandboxCreateRequest

::: dashscope.applications.agentstudio.sandbox.models.ConnectionOptions

::: dashscope.applications.agentstudio.sandbox.models.SandboxConnection

::: dashscope.applications.agentstudio.sandbox.models.SandboxInfo

::: dashscope.applications.agentstudio.sandbox.models.TemplateInfo

::: dashscope.applications.agentstudio.sandbox.models.TemplateMount

::: dashscope.applications.agentstudio.sandbox.models.BuildStatus

::: dashscope.applications.agentstudio.sandbox.models.AgentInstanceInfo

::: dashscope.applications.agentstudio.sandbox.models.AgentOperationInfo

::: dashscope.applications.agentstudio.sandbox.models.AgentPage

::: dashscope.applications.agentstudio.sandbox.models.AgentSessionInfo

::: dashscope.applications.agentstudio.sandbox.models.AgentTurnInfo

::: dashscope.applications.agentstudio.sandbox.models.AgentTemplateConfig

::: dashscope.applications.agentstudio.sandbox.models.TurnResult

::: dashscope.applications.agentstudio.sandbox.models.UploadedFile

::: dashscope.applications.agentstudio.sandbox.models.TemplateFile

::: dashscope.applications.agentstudio.sandbox.models.UploadTicket

::: dashscope.applications.agentstudio.sandbox.models.UploadRequest

::: dashscope.applications.agentstudio.sandbox.models.Record

::: dashscope.applications.agentstudio.sandbox.models.Input

::: dashscope.applications.agentstudio.sandbox.models.AgentImage


### Harness Agents

::: dashscope.applications.agentstudio.sandbox.agents.AgentsClient

::: dashscope.applications.agentstudio.sandbox.agents.AsyncAgentsClient

::: dashscope.applications.agentstudio.sandbox.agents.AgentHandle

::: dashscope.applications.agentstudio.sandbox.agents.AsyncAgentHandle

::: dashscope.applications.agentstudio.sandbox.agents.SessionHandle

::: dashscope.applications.agentstudio.sandbox.agents.AsyncSessionHandle

::: dashscope.applications.agentstudio.sandbox.agents.TurnHandle

::: dashscope.applications.agentstudio.sandbox.agents.AsyncTurnHandle

::: dashscope.applications.agentstudio.sandbox.agents.OperationHandle

::: dashscope.applications.agentstudio.sandbox.agents.AsyncOperationHandle

::: dashscope.applications.agentstudio.sandbox.agents.LaunchOperation

::: dashscope.applications.agentstudio.sandbox.agents.AsyncLaunchOperation


### Event subscriptions

::: dashscope.applications.agentstudio.sandbox.streaming.EventSubscription

::: dashscope.applications.agentstudio.sandbox.streaming.AsyncEventSubscription


### Sandbox instances

::: dashscope.applications.agentstudio.sandbox.sandboxes.SandboxesClient

::: dashscope.applications.agentstudio.sandbox.sandboxes.AsyncSandboxesClient

::: dashscope.applications.agentstudio.sandbox.sandboxes.SandboxHandle

::: dashscope.applications.agentstudio.sandbox.sandboxes.AsyncSandboxHandle


### Templates

::: dashscope.applications.agentstudio.sandbox.templates.TemplatesClient

::: dashscope.applications.agentstudio.sandbox.templates.AsyncTemplatesClient


### Template files

::: dashscope.applications.agentstudio.sandbox.template_files.TemplateFilesClient

::: dashscope.applications.agentstudio.sandbox.template_files.AsyncTemplateFilesClient


### Native Web UI

::: dashscope.applications.agentstudio.sandbox.web_ui.SandboxWebUi

::: dashscope.applications.agentstudio.sandbox.web_ui.WebUiOptions
