# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 Responses API example: stored responses, multi-turn
via previous_response_id, and SSE streaming.

State lives on the server: a stored response id is valid for 7 days.
For managed server-side history see conversations.py.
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

    # Non-streaming: input is a string or a sequence of typed items
    print("----- create response -----")
    resp = client.responses.create(
        model=MODEL,
        input="请用一句话介绍杭州",
    )
    print(resp.output_text)
    print(f"response_id={resp.id}, status={resp.status}")

    # Multi-turn: seed the next turn with previous_response_id
    # (mutually exclusive with conversation=...)
    print("----- follow-up via previous_response_id -----")
    follow_up = client.responses.create(
        model=MODEL,
        input="再用一句话介绍苏州",
        previous_response_id=resp.id,
    )
    print(follow_up.output_text)

    # Streaming: text_stream yields the output-text deltas as they
    # arrive; get_final_response() returns the merged Response.
    print("----- streaming response -----")
    stream = client.responses.create(
        model=MODEL,
        input="请用一句话介绍西湖",
        stream=True,
    )
    for text in stream.text_stream:
        print(text, end="", flush=True)
    print()

    # Stored-response lifecycle: get / delete, and list input items
    print("----- get / input_items / delete -----")
    fetched = client.responses.get(resp.id)
    print(f"status={fetched.status}")
    items = client.responses.input_items.list(resp.id)
    print(f"input items: {len(items.items)}")
    client.responses.delete(resp.id)


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   The SDK is a stateless wrapper: persist response ids yourself if
#   you need to resume sessions across processes (7-day retention).
# -------------------------------------------------------------
