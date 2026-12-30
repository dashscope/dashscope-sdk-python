---
description: "创建托管智能体、运行会话、消费事件、管理沙箱与 Harness Agent，并找到适合的 AgentStudio 示例。"
---
# AgentStudio

需要由服务托管智能体和会话时，使用 AgentStudio。如果应用自己维护消息历史、自己执行工具，先看[对话与工具调用](chat.md)。

## 跑通一轮托管会话

1. 设置 `DASHSCOPE_API_KEY` 与 `DASHSCOPE_WORKSPACE`，从 `client.agentstudio` 获取管理客户端。需要覆盖 AgentStudio 地址时，使用 `DASHSCOPE_AGENTSTUDIO_URL`，不要改普通推理的 `base_url` 来接入它。
2. 用 `studio.agents.create(...)` 创建智能体，再用 `studio.sessions.create(agent=agent.id, ...)` 开会话；需要时指定环境。
3. 调用 `studio.sessions.events.send(session.id, [user_message("你好")])` 发送事件。用 `with` 打开 `studio.sessions.events.stream(session.id)`，读取 `stream.text_stream` 或遍历原始事件。`running` 不表示回合结束；`idle` 加 `requires_action` 可能表示正在等待审批。
4. 学习时用测试工作空间；结束后归档演示会话及其他自己创建的资源。

挂载的 AgentStudio 客户端复用父客户端的 HTTP 连接池，专属地址优先于推理 `base_url`。读请求沿用配置的重试次数；创建会话、启动部署运行等管理写请求不由 SDK 自动重发，超时后请先查询资源状态。`text_stream` 只输出助手文本；需要用户消息或工具输出时请遍历原始事件。使用 `AsyncClient` 时，用 `async with await studio.sessions.events.stream(session.id) as stream:` 打开事件流。

## Deployments（部署）

部署每次运行都会创建会话，并使用部署中配置的资源和沙箱设置。
更新只影响新会话。使用 `AsyncClient` 时，对每次调用加 `await`。

使用已有智能体的 ID（`agent_id`）调用 `studio.deployments`。
下面的示例挂载 HTTPS 私有仓库的 `main` 分支和只读内置记忆库，
并将沙箱快照保留两天。

```python
import os

from dashscope.agentstudio import user_message

deployment = studio.deployments.create(
    name="project-report",
    agent={"id": agent_id},
    initial_events=[user_message("Prepare a project report.")],
    resources=[
        {
            "type": "git_repository",
            "url": os.environ["DASHSCOPE_GIT_URL"],
            "authorization_token": os.environ["DASHSCOPE_GIT_TOKEN"],
            "checkout": {"type": "branch", "name": "main"},
            "mount_path": "/workspace/repo",
        },
        {
            "type": "memory_store",
            "provider": "default",
            "memory_store_id": os.environ["DASHSCOPE_MEMORY_STORE_ID"],
            "access": "read_only",
        },
    ],
    sandbox={"enable_snapshot": True, "snapshot_persistent_seconds": 172800},
)
saved = studio.deployments.retrieve(deployment.id)
print(saved.resources[0].has_authorization_token, saved.sandbox.enable_snapshot)
```

- **Git 仓库**。公开仓库可省略 `authorization_token`。
  更新同一仓库地址时，省略令牌会保留原授权，传入新令牌会替换原授权。
  详情和列表只通过 `has_authorization_token` 返回令牌设置状态。
  可选的 `mount_path` 必须位于 `/workspace/` 下。
- **文件**。类型为 `file`，需提供 `file_id` 和位于 `/uploads/` 下的 `mount_path`。
- **记忆库**。同一部署中的记忆库须使用同一种提供方。
  两种记忆库都要传 `memory_store_id`，都不传 `mount_path`。
  内置记忆库使用 `default`。百炼记忆库使用 `agentstudio_memory`，
  必填 `entity_id`（4 至 64 个字符），可选 `project_ids`（最多 5 个不同的项目 ID）、
  `profile_schema` 和 `description`。两者都支持 `instructions`，
  可通过 `access` 设置只读（`read_only`）或读写（`read_write`）权限。
- **沙箱快照**。挂载 Git 仓库会强制开启快照。快照开启后默认保留 3 天。
  `snapshot_persistent_seconds` 的单位是秒，可设置为 1 至 30 个整天。
  关闭快照时省略保留时长。

更新时省略 `resources` 会保留全部挂载，传入列表会整体替换，
传入 `resources=[]` 会清空全部挂载。
下面的更新将上例的两项挂载替换为一个百炼记忆库，同时关闭快照。

```python
studio.deployments.update(
    deployment.id,
    resources=[
        {
            "type": "memory_store",
            "provider": "agentstudio_memory",
            "memory_store_id": os.environ["DASHSCOPE_BAILIAN_MEMORY_STORE_ID"],
            "entity_id": "user-123",
        },
    ],
    sandbox={"enable_snapshot": False},
)
```

## 沙箱、Harness Agent 与 Web UI

`client.agentstudio.sandbox` 在首次使用时挂载 Sandbox API，复用 AgentStudio 的地址和 HTTP 连接池（示例把 `dashscope.Client(base_url=...)` 指向 `DASHSCOPE_AGENTSTUDIO_URL`）。它提供 `templates`、`sandboxes`、`agents` 和 `template_files` 四个入口；也可以直接创建 `SandboxClient` / `AsyncSandboxClient`。

- 沙箱生命周期：`templates.create(TemplateCreateRequest(...))` → `templates.wait_ready(...)` → `sandboxes.create(SandboxCreateRequest(template_id=...))` → `instance.connect(...)`。结束后释放实例并删除模板。
- Harness Agent：`accepted = agents.launch_async(LaunchRequest(image=..., model_config=ModelConfig(...)))` 使用独立的模型凭据（`base_url`、`api_key`），不会复用平台 Key。
  在 `try` 中先用 `agent = accepted.wait()` 等待实例就绪，再用 `agent.default_session.submit(...).wait()` 跑一轮对话；在 `finally` 中调用 `agents.release(accepted.instance_id).wait()`，确认实例已释放。
- 复用已有的 Harness 沙箱时，用控制台中运行的 DeepSeek Harness 或 OpenClaw 沙箱 ID 替换示例中的 `sbx-...`。
  调用 `agent = agents.launch(LaunchRequest(sandbox_id="sbx-..."))` 后即可用 `agent.default_session` 对话。平台根据沙箱模板识别 Harness。
  **释放 Agent 会同时释放原沙箱。** 如需保留实例，请勿调用 `agent.release()` 或 `agents.release(agent.id)`。
- 原生 Web UI：`sandboxes.open_web_ui(image, WebUiOptions(...))` 返回 `preview_url`。`preview.close()` 只释放自己新建的资源，复用的实例和模板会保留。

| 下一步 | 示例 |
| --- | --- |
| 跑通环境 → 智能体 → 会话 → 流式回复 | [AgentStudio 快速开始](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio.py) |
| 定时运行并查询执行记录 | [部署示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_deployments.py) |
| 发布、固定版本、绑定并归档 Workflow | [Dynamic Workflow 配方](recipes.md#dynamic-workflow) |
| 管理沙箱模板与实例 | [沙箱生命周期](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox.py) |
| 用独立模型凭据跑一轮 Harness Agent | [沙箱 Agent](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_agent.py) |
| 打开原生 Harness Web UI 预览 | [沙箱 Web UI](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_web_ui.py) |

事件辅助函数、工具审批和异步资源类见 [AgentStudio API](../reference/agentstudio.md)。
