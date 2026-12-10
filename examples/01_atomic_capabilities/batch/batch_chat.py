# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 Batch Chat example: queued, synchronous, discounted
single-request chat through the dedicated batch gateway.

Keeps the real-time Chat call shape but the request queues and the
complete result returns at once. Non-streaming; only successfully
executed requests are billed (limited-time 50% discount). For many
requests in one file use the file-input Batch workflow (batch_jobs.py).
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
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "请用一句话介绍杭州"},
]


if __name__ == "__main__":
    client = dashscope.Client()

    # Queued batch chat: the connection is held until the request is
    # scheduled, then the full completion returns (no stream option).
    print("----- batch chat request -----")
    completion = client.batch_chat.completions.create(
        model=MODEL,
        messages=MESSAGES,
    )
    print(completion.output_text)
    print(
        f"usage: {completion.usage.total_tokens} tokens, "
        f"request_id: {completion.request_id}",
    )


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   Batch Chat queues can hold the connection for a long time: raise
#   the request timeout accordingly. It is an independent billing item
#   (no prepaid plans / free quota / context cache).
# -------------------------------------------------------------
