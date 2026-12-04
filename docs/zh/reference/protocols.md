---
description: "native、OpenAI 兼容与 Anthropic 兼容协议适配器 API 参考。"
---
# 协议与传输

`dashscope.protocols` 在不同传输协议之间转换对话请求与响应，
同一个 `client.chat.completions` 调用可以使用 DashScope 原生协议、
OpenAI 兼容协议或 Anthropic 兼容协议。通过 `Client(protocol="openai")`
（或 `protocol` 配置项 / `DASHSCOPE_PROTOCOL` 环境变量）选择；
合法值为 `native`、`openai`、`anthropic`。

| 调用场景 | 传输方式 | 如何选择 |
| --- | --- | --- |
| 非流式对话 | HTTP/JSON | `Client(protocol=...)` 选择对话请求与响应的格式。 |
| 流式对话 | HTTP，响应使用 SSE | 使用同一适配器并传入 `stream=True`；见[对话与流式](../guides/chat.md)。 |
| 双工语音和实时对话 | WebSocket | 按会话类型选择[语音资源](audio.md)；对话的 `protocol` 选项不切换语音协议。 |

!!! tip "优先级"
    `Client(protocol=...)` → 显式 `dashscope.settings.protocol` →
    `DASHSCOPE_PROTOCOL` → `config.toml` 中的 `protocol` → `native`。
    见[配置指南](../guides/configuration.md)。

## 基础契约

::: dashscope.protocols.base.ChatProtocol

::: dashscope.protocols.base.ChatRequest

## 适配器

::: dashscope.protocols.native.NativeProtocol

::: dashscope.protocols.openai.OpenAIProtocol

::: dashscope.protocols.anthropic.AnthropicProtocol

::: dashscope.protocols.anthropic.detect_web_search_tool

::: dashscope.protocols.anthropic.system_has_billing_header

::: dashscope.protocols.anthropic.ensure_billing_header

## 注册表

::: dashscope.protocols.get_protocol
