# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 Conversations API example: server-side conversation
context for the Responses API.

A conversation's items are injected as history automatically, and each
response's input and output are appended back to it -- no client-side
history management needed.
"""

import os

import dashscope

# Authentication: the client reads the API key from the
# DASHSCOPE_API_KEY environment variable by default; you can also
# pass it explicitly via dashscope.Client(api_key="sk-xxx").
# The model can be overridden via the DASHSCOPE_MODEL environment
# variable.
MODEL = os.environ.get("DASHSCOPE_MODEL", "qwen3.7-plus")


if __name__ == "__main__":
    client = dashscope.Client()

    # Create a conversation (metadata: up to 16 string pairs)
    print("----- create conversation -----")
    conv = client.conversations.create(
        metadata={"topic": "city-intro"},
    )
    print(f"conversation_id={conv.id}")

    # Responses inside the conversation: history is injected and the
    # new input/output are appended server-side automatically.
    print("----- first turn -----")
    first = client.responses.create(
        model=MODEL,
        input="请用一句话介绍杭州",
        conversation=conv.id,
    )
    print(first.output_text)

    print("----- second turn (history injected automatically) -----")
    second = client.responses.create(
        model=MODEL,
        input="它和苏州哪个更适合周末游？",
        conversation=conv.id,
    )
    print(second.output_text)

    # Inspect the accumulated items (cursor-paged)
    print("----- list conversation items -----")
    items = client.conversations.items.list(conv.id)
    for item in items.items:
        print(f"item_id={item.id}, type={item.type}")

    # Update metadata, then clean up
    print("----- update / delete conversation -----")
    client.conversations.update(conv.id, metadata={"topic": "done"})
    deleted = client.conversations.delete(conv.id)
    print(f"deleted={deleted.deleted}")


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   conversation=... and previous_response_id are mutually exclusive;
#   pick one context mechanism per call. Limits are pre-validated
#   locally (<=20 items per create/add, metadata key<=64/value<=512).
# -------------------------------------------------------------
