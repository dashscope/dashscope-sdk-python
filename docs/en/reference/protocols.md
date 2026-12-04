---
description: "API reference for native, OpenAI-compatible and Anthropic-compatible protocol adapters."
---
# Protocols and transport

`dashscope.protocols` translates chat requests and responses between wire
protocols, so the same `client.chat.completions` call can speak the DashScope
native protocol, the OpenAI-compatible protocol or the Anthropic-compatible
protocol. Select one with `Client(protocol="openai")` (or the `protocol`
setting / `DASHSCOPE_PROTOCOL` environment variable); valid values are
`native`, `openai` and `anthropic`.

| Surface | Transport | Selection |
| --- | --- | --- |
| Regular chat | HTTP/JSON | `Client(protocol=...)` selects the chat request and response format. |
| Streaming chat | HTTP with SSE responses | Use the same adapter and pass `stream=True`. See [chat and streaming](../guides/chat.md). |
| Duplex speech and realtime voice | WebSocket | Use the [audio resource](audio.md) for the intended session. The chat `protocol` setting does not select an audio protocol. |

!!! tip "Precedence"
    `Client(protocol=...)` → `dashscope.settings.protocol` (explicit override) →
    `DASHSCOPE_PROTOCOL` → `protocol` in `config.toml` → `native`.
    See the [configuration guide](../guides/configuration.md).

## Base contract

::: dashscope.protocols.base.ChatProtocol

::: dashscope.protocols.base.ChatRequest

## Adapters

::: dashscope.protocols.native.NativeProtocol

::: dashscope.protocols.openai.OpenAIProtocol

::: dashscope.protocols.anthropic.AnthropicProtocol

::: dashscope.protocols.anthropic.detect_web_search_tool

::: dashscope.protocols.anthropic.system_has_billing_header

::: dashscope.protocols.anthropic.ensure_billing_header

## Registry

::: dashscope.protocols.get_protocol
