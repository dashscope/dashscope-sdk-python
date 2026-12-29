# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 Anthropic Messages example: native typed content
blocks and SSE streaming via client.messages.

Distinct from Client(protocol="anthropic").chat, which normalizes the
same wire onto canonical chat types. Bailian specifics: temperature
range is [0, 2); output_config.effort replaces the deprecated
thinking.budget_tokens.
"""

import os

import dashscope

# Authentication: the client reads the API key from the
# DASHSCOPE_API_KEY environment variable by default; you can also
# pass it explicitly via dashscope.Client(api_key="sk-xxx").
# The model can be overridden via the DASHSCOPE_MODEL environment
# variable.
MODEL = os.environ.get("DASHSCOPE_MODEL", "qwen3.7-plus")

MESSAGES = [
    {"role": "user", "content": "请用一句话介绍杭州"},
]


if __name__ == "__main__":
    client = dashscope.Client()

    # Non-streaming: content is an array of typed blocks
    # (text / thinking / tool_use / server-tool results)
    print("----- create message -----")
    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system="You are a helpful assistant.",
        messages=MESSAGES,
    )
    print(message.text)
    for block in message.content:
        print(f"block type: {block.type}")

    # Streaming: text_stream yields text deltas; thinking_stream
    # yields thinking deltas when thinking is enabled.
    print("----- streaming message -----")
    stream = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=MESSAGES,
        stream=True,
    )
    for text in stream.text_stream:
        print(text, end="", flush=True)
    print()
    # stream.get_final_message() merges the events into one
    # AnthropicMessage (including usage).

    # Bailian extensions: effort-based reasoning and explicit cache
    # (effort tiers differ per model; cache ttl: 5m default / 1h)
    print("----- output_config + cache_control -----")
    tuned = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=MESSAGES,
        output_config={"effort": "low"},
        cache_control={"type": "ephemeral"},
    )
    print(tuned.text)


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   This endpoint has no /v1/models: use client.models for discovery.
#   Declaring a server web_search tool auto-injects the billing marker.
# -------------------------------------------------------------
