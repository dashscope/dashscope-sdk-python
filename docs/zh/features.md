---
description: "Python SDK 特性总览：资源入口、调用方式、协议、配置、调试与兼容策略。"
---
# 特性

DashScope Python SDK 是阿里云百炼的类型化、资源式客户端。一个 `Client` 让各资源共享 HTTP 连接池；通过关键字参数构造请求，通过类型化响应读取结果，例如 `resp.output_text`。

## 资源一览 { #resource-map }

| 能力 | 客户端入口 | 指南 |
| --- | --- | --- |
| 对话与工具调用 | `client.chat` | [对话与流式](guides/chat.md) |
| 多模态理解 | `client.multimodal` | [多模态](guides/multimodal.md) |
| 向量化与重排 | `client.embeddings`、`client.rerank` | [向量化与重排](guides/embeddings-rerank.md) |
| 图像与视频生成 | `client.images`、`client.videos` | [图像与视频](guides/images-videos.md) |
| 语音与会议 | `client.audio`、`client.tingwu` | [语音](guides/audio.md) |
| 文件、模型与微调 | `client.files`、`client.models`、`client.fine_tunes`、`client.deployments` | [文件与微调](guides/files-finetunes.md) |
| 托管智能体与 Workflow | `client.agentstudio` | [AgentStudio](guides/agentstudio.md) |
| Token 计数 | `client.tokenization` | [分词器](guides/tokenization.md) |
| 应用与决策 | `client.apps`、`client.decision` | [客户端资源](reference/resources.md) |
| 批量与有状态 API | `client.batches`、`client.batch_chat`、`client.responses`、`client.conversations`、`client.messages` | [客户端资源](reference/resources.md) |

查最小调用写法见[能力速查示例](guides/recipes.md)；找源码与运行命令见[示例中心](examples.md)。

## 同步与异步 { #sync-async }

- `Client` 用于同步调用；`AsyncClient` 的异步请求用 `await`，流式结果用 `async for` 消费。分别用 `with` 和 `async with` 管理生命周期。
- 双工语音 WebSocket 会话使用同步客户端；异步语音可选择 HTTP TTS 或批量转写。

见[异步客户端](guides/async.md)。

## 流式输出 { #streaming }

对话流式响应通过 SSE 返回增量。`ChatStream` 提供 `text_stream`、`reasoning_stream` 和 `get_final_message()`，按所需结果选择一种消费方式。同一个流只能消费一次，断流后不会自动续传。

见[对话与流式](guides/chat.md)。

## 协议与传输 { #protocols }

- **对话：** 普通请求走 HTTP/JSON、流式响应走 SSE。通过 `Client(protocol=...)` 或 `DASHSCOPE_PROTOCOL` 为同一个对话接口选择 `native`、`openai` 或 `anthropic` 协议。见[协议适配器](reference/protocols.md)。
- **双工语音：** 合成、识别和实时会话中需要双向传输的接口使用 WebSocket；按任务选择 [HTTP 或 WebSocket 语音接口](guides/audio.md)，Qwen Live 有[单独的接入流程](guides/qwen-live-python-sdk.md)。

## 批量任务与有状态 API { #batch }

- `client.batches` 提供 OpenAI 兼容的 Batch 工作流：上传 JSONL 文件、
  创建折扣批量任务，轮询或 `wait` 等待结果。
- `client.batch_chat` 保持同步对话调用形态，但请求进入折扣批量网关
  排队，一次性返回完整结果。
- `client.responses` 是可存储响应的 Responses API，支持 SSE 流式；
  `client.conversations` / `client.messages` 为其维护服务端会话历史。
- `client.fine_tunes.compress` 提交模型压缩（量化）任务。

见[客户端资源](reference/resources.md)。

## 配置与请求选项 { #configuration }

客户端配置按「显式参数 → `dashscope.settings` → 环境变量 → `~/.dashscope/config.toml` → 默认值」解析，API Key 还可回退到本地密钥文件。端点、地域、工作空间、超时和重试可在客户端级设置；支持的资源方法也可逐次覆盖凭据、工作空间、额外请求头和重试次数。

见[配置指南](guides/configuration.md)。

## 错误与诊断 { #errors }

失败默认抛出类型化 `DashScopeError`，可读取错误码、HTTP 状态和请求 ID。HTTP 请求按策略重试可重试的失败；流式调用开始迭代后不会自动重连。读取 `error.diagnosis`，命中规则时可获得本地修复建议。

见[错误与诊断](guides/errors.md)。

## 本地开发 { #local-development }

- **Mock 调试：** 注入 `httpx.MockTransport` 自定义测试响应，或使用 dev mock 的 `static` / `replay` 离线验证 HTTP。`record` 会调用真实服务，可能计费。见[本地 Mock 调试](guides/local-mock.md)。
- **分词：** `client.tokenization.count()` 请求服务端计数；`get_tokenizer()` 用已有 Qwen 词表在本地估算 Token 预算。首次没有可用词表时可能下载。见[分词器](guides/tokenization.md)。

## SDK 专属能力 { #sdk-specific }

- **命令行与 SDK Expert：** [`dashscope` CLI](cli.md)支持脚本调用和机器可读输出；通过 `dashscope[expert]` 安装可选的 [SDK Expert](guides/expert.md)。
- **Agentic RL：** `client.rl` 管理数据集、函数和训练任务；`dashscope.applications.finetune.AgenticRL` 提交训练任务并可配合自定义 reward / rollout 流程。见 [Agentic RL 参考](reference/agentic-rl.md)。
- **管控面：** 可选的 `dashscope.management.ManagementClient`（`pip install 'dashscope[management]'`）通过 RAM OpenAPI 只读查询工作空间、API Key、账单与 TokenPlan，使用阿里云 AK/STS 凭证签名，而非 DashScope API Key。当前仅支持只读操作。见[管控面（RAM OpenAPI）](reference/management.md)。
- **跨地域发现：** `RegionRouter` 通过探测由调用方显式提供的分地域客户端，回答“哪些地域提供该模型”——仅做发现，需 `allow_cross_region=True` 显式开启，不做自动跨地域回退。见[跨地域发现](reference/region-router.md)。

## 旧版兼容 { #legacy }

2.x 新开发使用资源式客户端。冻结的 1.x 公共 API 仍可从历史路径导入（如 `from dashscope import Generation`），由 `dashscope.legacy_1x` 实现。见[迁移指南](migration.md)与[旧版 API](reference/legacy.md)。
