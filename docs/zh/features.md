---
description: "dashscope SDK 特性总览：类型化资源、同步/异步、协议、流式、错误、dev mock、CLI 与 1.x 兼容。"
---
# 特性

dashscope SDK 是面向阿里云百炼（Model Studio / DashScope）的
类型化、资源式客户端。亮点如下：

## 类型化资源客户端

- 一个 `Client()` 持有 keep-alive 连接池，供所有资源共享。
- 能力以类型化命名空间挂在客户端上：`client.chat`、`client.images`、
  `client.audio`、`client.files`、`client.fine_tunes`、`client.batches`、
  `client.responses`……
- 响应是类型化对象：直接读 `resp.output_text`、`resp.usage.total_tokens`，
  不再翻原始 dict。
- 失败默认抛出类型化异常——无需手动检查 `status_code`。

见[客户端与配置](reference/client.md)。

## 同步与异步，同一套接口

- `dashscope.AsyncClient()` 逐方法镜像同步客户端。
- 共享的分层配置：参数 → `dashscope.settings` → 环境变量 →
  `~/.dashscope/config.toml`。
- 例外：双工语音 WebSocket 会话仅支持同步。

## 一个客户端，三种协议

- 同一个 `client.chat.completions` 调用可使用 DashScope `native`、
  OpenAI 兼容或 Anthropic 兼容传输协议。
- 通过 `Client(protocol="openai")`、`protocol` 配置项或
  `DASHSCOPE_PROTOCOL` 选择。

见[协议适配器](reference/protocols.md)。

## 像读文本一样的流式

- `ChatStream` 提供 `.text_stream`、`.reasoning_stream` 与
  `.get_final_message()`——要么迭代纯字符串，要么一次性聚合整个流
  得到类型化消息；流是一次性的，两种方式二选一。
- SSE 传输；建流前自动重试连接失败与可重试的 HTTP 状态。
  建流后中断不会自动重连或续传，由调用方处理。

见[对话（Chat）](reference/chat.md)。

## 批量任务与有状态 API

- `client.batches` 提供 OpenAI 兼容的 Batch 工作流：上传 JSONL 文件、
  创建折扣批量任务，轮询或 `wait` 等待结果。
- `client.batch_chat` 保持同步对话调用形态，但请求进入折扣批量网关
  排队，一次性返回完整结果。
- `client.responses` 是可存储响应的 Responses API，支持 SSE 流式；
  `client.conversations` / `client.messages` 为其维护服务端会话历史。
- `client.fine_tunes.compress` 提交模型压缩（量化）任务。

见[客户端资源](reference/resources.md)。

## WebSocket 实时语音

- `client.audio` 下的语音合成（TTS）、识别（ASR）、omni 实时与
  Qwen Live 会话。
- 音色与热词定制资源。

见[语音（Audio）](reference/audio.md)与
[Qwen Live 指南](guides/qwen-live-python-sdk.md)。

## 类型化错误与自诊断

- `DashScopeError` 异常体系覆盖传输、校验、HTTP 状态与 WebSocket 失败，
  附带 `code`、`request_id` 与响应体。
- 可选的本地诊断把失败转化为结构化双语修复建议，见 `error.diagnosis`。

见[错误（Errors）](reference/errors.md)与[开发工具](reference/devkit.md)。

## 用 dev mock 离线开发

- `static` / `replay` 模式离线走通 HTTP 请求路径，不消耗云端 token。
- `record` 会发送真实请求，可能产生费用，并保存响应供后续离线回放。
- 关闭时零开销；成功路径上不导入任何相关代码。

见[开发工具](reference/devkit.md)。

## 托管智能体与智能体强化学习

- `dashscope.applications.agentstudio`：独立子 SDK，覆盖托管智能体、
  会话、环境、部署、记忆、技能与密钥库。
- `dashscope.applications.finetune.AgenticRL` 提交训练任务；
  本地编写 rollout 处理器，用装饰器注册 reward 处理器。

见 [AgentStudio](reference/agentstudio.md)与
[强化学习微调](reference/agentic-rl.md)。

## 管控面与跨地域发现

- 可选的 `dashscope.management.ManagementClient`
  （`pip install 'dashscope[management]'`）通过 RAM OpenAPI 只读查询
  工作空间、API Key、账单与 TokenPlan，使用阿里云 AK/STS 凭证签名，
  而非 DashScope API Key。当前仅支持只读操作。
- `RegionRouter` 通过探测由调用方显式提供的分地域客户端，回答
  “哪些地域提供该模型”——仅做发现，需 `allow_cross_region=True`
  显式开启，不做自动跨地域回退。

见[管控面（RAM OpenAPI）](reference/management.md)与
[跨地域发现](reference/region-router.md)。

## 真正的命令行

- `dashscope` CLI 覆盖对话、语音、图像、文件、微调、部署、RL、应用等，
  全局选项一致，支持机器可读输出（`-o json`）。
- 可选交互式 AI 助手：`pip install "dashscope[expert]"`，见
  [SDK 专家（AgenticX）](guides/expert.md)。

见[命令行工具](cli.md)。

## 1.x 兼容，已冻结

- 完整 1.x 公共接口仍可从历史路径导入
  （`from dashscope import Generation`），由 `dashscope.legacy_1x` 下
  的冻结门面实现。

见[旧版 1.x](reference/legacy.md)。
