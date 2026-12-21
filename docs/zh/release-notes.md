---
description: "dashscope Python SDK 发行说明与变更日志指引，含 2.0 亮点。"
---
# 发行说明

逐版本的权威变更日志发布在
[GitHub Releases](https://github.com/dashscope/dashscope-sdk-python/releases)。
下方近期发布表格在文档构建时从 GitHub Releases 渲染，
发布新版本后会自动刷新；点击各 tag 可查看完整发布说明。
文档对应源码版本：**{{ sdk_version }}**。已发布版本见下方列表。

{{ release_notes }}

## 2.0 亮点

2.0 引入了沿用 OpenAI SDK 使用体验的资源式客户端：

- **入口** —— `client.chat.completions.create(...)` 取代模块级静态类；
  一行式 `dashscope.chat("qwen-plus", "...")`。
- **响应** —— 类型化对象（`resp.output_text`、`resp.usage.total_tokens`），
  取代原始 dict 式结果。
- **错误** —— 默认抛出类型化 `DashScopeError` 异常。
- **流式** —— `ChatStream` 提供 `.text_stream`、`.reasoning_stream` 与
  `.get_final_message()`。
- **协议** —— 对话补全可通过 `protocol=` 选择 `native`、`openai` 或 `anthropic` 适配器。见[协议与传输](reference/protocols.md)。
- **异步** —— 2.0 引入 `dashscope.AsyncClient()`。当前 2.x 支持异步 HTTP 语音合成和批量转写；双工 WebSocket 语音会话仍仅支持同步。见[异步客户端](guides/async.md)。
- **连接** —— 每客户端一个 keep-alive 连接池，跨资源共享。
- **配置** —— 分层：参数 → `dashscope.settings` → 环境变量 →
  `~/.dashscope/config.toml`。

## 1.x 版本线

1.x API 为向后兼容保留在 `dashscope.legacy_1x` 下，仍可从 `dashscope`
根模块导入。该层已冻结：新能力只进入 2.x 接口。
见[旧版 1.x](reference/legacy.md)。
