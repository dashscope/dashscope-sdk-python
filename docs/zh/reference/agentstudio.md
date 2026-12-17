---
description: "AgentStudio 子 SDK API 参考：托管智能体、会话、部署、记忆与密钥库。"
---
# AgentStudio（托管智能体）

`dashscope.applications.agentstudio` 是 AgentStudio 托管智能体 API 的
子 SDK：智能体、会话、事件、环境、部署、记忆、技能、密钥库、
安全与 Webhook。所有资源都通过它自己的客户端访问：

```python
from dashscope.applications.agentstudio import Client
from dashscope.applications.agentstudio import user_message

client = Client(api_key="sk-xxx")
agent = client.agents.create(name="demo", model="qwen-plus")
session = client.sessions.create(agent=agent.id)
client.sessions.events.send(session.id, [user_message("你好！")])
with client.sessions.events.stream(session.id) as stream:
    for event in stream:
        print(event.type)
        # session_status 也可能是 running，只在结束态退出
        if event.session_status in ("idle", "terminated"):
            break
```

!!! note "会话状态与文本消费"
    `session_status` 事件既可能报告 `running`（运行中），也可能报告
    `idle` / `terminated` 等结束态——不能把第一个 `session_status`
    当作运行结束。只关心文本回复时，直接用 `stream.text_stream`：
    它产出智能体消息的文本，并在会话到达结束态时自动停止。
    若智能体使用需要审批的工具，会话会以 `idle` +
    `stop_reason.type == "requires_action"` 暂停等待审批：用
    `user_tool_approval_response` 提交审批结果后会话继续运行。

每个资源类都有异步孪生类（`AsyncAgents`、`AsyncSessions`……），
通过 `AsyncClient` 以相同方式使用。

## 客户端

::: dashscope.applications.agentstudio.Client

::: dashscope.applications.agentstudio.AsyncClient

## 智能体与会话

::: dashscope.applications.agentstudio.resources.agents.Agents

::: dashscope.applications.agentstudio.resources.agents.AsyncAgents

::: dashscope.applications.agentstudio.resources.sessions.Sessions

::: dashscope.applications.agentstudio.resources.sessions.AsyncSessions

::: dashscope.applications.agentstudio.resources.session_events.SessionEvents

::: dashscope.applications.agentstudio.resources.session_events.AsyncSessionEvents

## 会话 Inbox（消息引导）

任务运行中提交的消息默认以 `next_turn` 等待。通过
`client.sessions.inbox.list(session_id)` 获取有序等待项及终态 `steered`
投影，再把等待消息引导到当前运行中的任务。引导不会创建新 Turn，也不会
中断正在进行的模型调用或工具执行。

若想在发送时直接引导（而非先排队再引导），给 `client.sessions.events.send(...)`
传 `delivery=DeliveryMode.STEER`；默认 `next_turn`（或不传 `delivery`）则排队。

```python
inbox = client.sessions.inbox.list(session_id)
if inbox.items:
    result = client.sessions.inbox.steer(
        session_id,
        inbox.items[0].event_id,
    )
```

编辑使用 `edit(..., expected_version=...)` 做乐观并发控制；撤回等待项使用
`cancel(...)`。异步客户端通过 `client.sessions.inbox` 提供同名方法。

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

## Dynamic Workflow

通过 `client.dynamic_workflows` 管理已发布的 JavaScript Workflow；
创建、更新成功即产生发布版本，执行由 Agent 的 Workflow 工具发起。

```python
from dashscope.applications.agentstudio import Client

client = Client(workspace="YOUR_WORKSPACE_ID")
workflow = client.dynamic_workflows.create(
    name="sum-workflow",
    script="export const meta={name:'sum-workflow'}; return {sum:Number(args.a)+Number(args.b)};",
)
agent = client.agents.create(
    name="workflow-coordinator",
    model="qwen-plus",
    multiagent={
        "type": "coordinator",
        "agents": [],
        "workflows": {
            "type": "enabled",
            "inline_agents": {"type": "enabled"},
            "predefined_agents": [],
        },
        "reuse_workflows": {
            "type": "enabled",
            "workflows": [{"id": workflow.id, "version": workflow.version}],
        },
    },
)
```

更新时省略字段表示保持原值，`description=None` 可清空描述，
`input_schema=None` 或 `{}` 可清空输入约束，空更新不增加版本。
`archive` 只设置归档标志；已归档资源仍可查询详情和历史版本。
`list` 支持 `limit`、`page`、`include_archived`，`list_versions`
支持 `limit`、`page`，均返回可继续迭代的游标分页对象。
修改 Agent 并传入 `multiagent` 时，需完整发送要保留的 `agents`、
`workflows` 和 `reuse_workflows` 配置，并在新 Session 中使用更新后的
Agent 版本。

`multiagent.advisor` 采用三态更新语义：

1. 省略 `advisor`：保留现有 Advisor 配置；
2. 传入 `AdvisorConfig.enabled("<model_id>")`：启用或替换 Advisor 配置；
3. 显式传入 `advisor=None`（或赋值 `agent.multiagent.advisor = None`）：
   清空 Advisor 配置。

```python
from dashscope.applications.agentstudio import AdvisorConfig
from dashscope.applications.agentstudio.types import MultiAgentConfig

# 从当前 Agent 保留已有的 agents / workflows / reuse_workflows。
# 注意：传入 agents=[] 会清空现有子代理编队，仅适用于 Advisor-only 模式。
existing = agent.multiagent
base = {
    "agents": existing.agents if existing else [],
    "workflows": existing.workflows if existing else None,
    "reuse_workflows": existing.reuse_workflows if existing else None,
}

# 1) 省略 advisor：保留现有配置
client.agents.update(
    agent.id,
    version=agent.version,
    name=agent.name,
    multiagent=MultiAgentConfig(**base),
)

# 2) 启用或替换 advisor
client.agents.update(
    agent.id,
    version=agent.version,
    name=agent.name,
    multiagent=MultiAgentConfig(
        **base,
        advisor=AdvisorConfig.enabled("qwen3.8-max"),
    ),
)

# 3) 显式清空 advisor（也可直接赋值 existing.advisor = None）
client.agents.update(
    agent.id,
    version=agent.version,
    name=agent.name,
    multiagent=MultiAgentConfig(**base, advisor=None),
)
```

可运行的管理流程及 Agent 固定版本绑定示例见
[Dynamic Workflow 指南](../guides/recipes.md#dynamic-workflow)。

::: dashscope.applications.agentstudio.resources.dynamic_workflows.DynamicWorkflows

::: dashscope.applications.agentstudio.resources.dynamic_workflows.AsyncDynamicWorkflows

## 环境与部署

::: dashscope.applications.agentstudio.resources.environments.Environments

::: dashscope.applications.agentstudio.resources.environments.AsyncEnvironments

::: dashscope.applications.agentstudio.resources.deployments.Deployments

::: dashscope.applications.agentstudio.resources.deployments.AsyncDeployments

::: dashscope.applications.agentstudio.resources.deployments.DeploymentRuns

::: dashscope.applications.agentstudio.resources.deployments.AsyncDeploymentRuns

## 文件

::: dashscope.applications.agentstudio.resources.files.Files

::: dashscope.applications.agentstudio.resources.files.AsyncFiles

::: dashscope.applications.agentstudio.resources.files.FileContent

## 记忆

::: dashscope.applications.agentstudio.resources.memory_stores.MemoryStores

::: dashscope.applications.agentstudio.resources.memory_stores.AsyncMemoryStores

::: dashscope.applications.agentstudio.resources.memory_stores.Memories

::: dashscope.applications.agentstudio.resources.memory_stores.AsyncMemories

::: dashscope.applications.agentstudio.resources.memory_stores.MemoryVersions

::: dashscope.applications.agentstudio.resources.memory_stores.AsyncMemoryVersions

## 技能

::: dashscope.applications.agentstudio.resources.skills.Skills

::: dashscope.applications.agentstudio.resources.skills.AsyncSkills

::: dashscope.applications.agentstudio.resources.skills.SkillVersions

::: dashscope.applications.agentstudio.resources.skills.AsyncSkillVersions

## 密钥库与凭证

::: dashscope.applications.agentstudio.resources.vaults.Vaults

::: dashscope.applications.agentstudio.resources.vaults.AsyncVaults

::: dashscope.applications.agentstudio.resources.vaults.Credentials

::: dashscope.applications.agentstudio.resources.vaults.AsyncCredentials

## 安全与 Webhook

::: dashscope.applications.agentstudio.resources.security.Security

::: dashscope.applications.agentstudio.resources.security.AsyncSecurity

::: dashscope.applications.agentstudio.resources.webhook_endpoints.WebhookEndpoints

::: dashscope.applications.agentstudio.resources.webhook_endpoints.AsyncWebhookEndpoints

## 用量（Usage）

`client.usage` —— 工作空间、智能体与会话的用量汇总及趋势。

::: dashscope.applications.agentstudio.resources.usage.Usage

::: dashscope.applications.agentstudio.resources.usage.AsyncUsage

## 客户端事件辅助函数

::: dashscope.applications.agentstudio.user_message

::: dashscope.applications.agentstudio.user_interrupt

::: dashscope.applications.agentstudio.user_tool_result

::: dashscope.applications.agentstudio.user_custom_tool_result

::: dashscope.applications.agentstudio.user_tool_approval_response

::: dashscope.applications.agentstudio.user_define_outcome

## 核心类型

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

## 请求参数类型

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

## 常量与枚举

::: dashscope.applications.agentstudio.SessionStatus

::: dashscope.applications.agentstudio.SSEEventType

::: dashscope.applications.agentstudio.StopReasonType

::: dashscope.applications.agentstudio.PermissionPolicyType

::: dashscope.applications.agentstudio.WebhookStatus

::: dashscope.applications.agentstudio.WebhookEventType

::: dashscope.applications.agentstudio.WebhookDeliveryStatus

::: dashscope.applications.agentstudio.WebhookDisabledReason

## 分页、传输与异常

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

通过 AgentStudio 客户端的 `client.sandbox`，或直接创建 `SandboxClient` /
`AsyncSandboxClient`，管理模板、实例、文件、托管 Harness Agent 和原生 Web UI。

### 客户端

::: dashscope.applications.agentstudio.sandbox.client.SandboxClient

::: dashscope.applications.agentstudio.sandbox.client.AsyncSandboxClient


### 异常

::: dashscope.applications.agentstudio.sandbox.exceptions.SandboxAPIError

::: dashscope.applications.agentstudio.sandbox.exceptions.SandboxWaitTimeoutError


### 类型与请求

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


### Harness Agent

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


### 事件订阅

::: dashscope.applications.agentstudio.sandbox.streaming.EventSubscription

::: dashscope.applications.agentstudio.sandbox.streaming.AsyncEventSubscription


### Sandbox 实例

::: dashscope.applications.agentstudio.sandbox.sandboxes.SandboxesClient

::: dashscope.applications.agentstudio.sandbox.sandboxes.AsyncSandboxesClient

::: dashscope.applications.agentstudio.sandbox.sandboxes.SandboxHandle

::: dashscope.applications.agentstudio.sandbox.sandboxes.AsyncSandboxHandle


### 模板

::: dashscope.applications.agentstudio.sandbox.templates.TemplatesClient

::: dashscope.applications.agentstudio.sandbox.templates.AsyncTemplatesClient


### 模板文件

::: dashscope.applications.agentstudio.sandbox.template_files.TemplateFilesClient

::: dashscope.applications.agentstudio.sandbox.template_files.AsyncTemplateFilesClient


### 原生 Web UI

::: dashscope.applications.agentstudio.sandbox.web_ui.SandboxWebUi

::: dashscope.applications.agentstudio.sandbox.web_ui.WebUiOptions
