---
description: "创建托管智能体、运行会话、消费事件并找到适合的 AgentStudio 示例。"
---
# AgentStudio

需要由服务托管智能体和会话时，使用 AgentStudio。如果应用自己维护消息历史、自己执行工具，先看[对话与工具调用](chat.md)。

## 跑通一轮托管会话

1. 设置 `DASHSCOPE_API_KEY` 与 `DASHSCOPE_WORKSPACE`，从 `client.agentstudio` 获取管理客户端。需要覆盖 AgentStudio 地址时，使用 `DASHSCOPE_AGENTSTUDIO_URL`，不要改普通推理的 `base_url` 来接入它。
2. 用 `studio.agents.create(...)` 创建智能体，再用 `studio.sessions.create(agent=agent.id, ...)` 开会话；需要时指定环境。
3. 调用 `studio.sessions.events.send(session.id, [user_message("你好")])` 发送事件。用 `with` 打开 `studio.sessions.events.stream(session.id)`，读取 `stream.text_stream` 或遍历原始事件。`running` 不表示回合结束；`idle` 加 `requires_action` 可能表示正在等待审批。
4. 学习时用测试工作空间；结束后归档演示会话及其他自己创建的资源。

| 下一步 | 示例 |
| --- | --- |
| 跑通环境 → 智能体 → 会话 → 流式回复 | [AgentStudio 快速开始](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio.py) |
| 定时运行并查询执行记录 | [部署示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_deployments.py) |
| 发布、固定版本、绑定并归档 Workflow | [Dynamic Workflow 配方](recipes.md#dynamic-workflow) |

事件辅助函数、工具审批和异步资源类见 [AgentStudio API](../reference/agentstudio.md)。
