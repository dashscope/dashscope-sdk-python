# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Real-call smoke: llama-index-llms-dashscope on the candidate SDK.

The integration pins dashscope==1.22.2 (0.8.0); CI overrides the pin with
the candidate build, so this script verifies runtime compatibility.
"""

import asyncio
import json
import os
import sys
import time
import traceback

import dashscope
from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels

KEY = os.environ.get("DASHSCOPE_API_KEY", "").strip()
if not KEY:
    sys.exit("DASHSCOPE_API_KEY not set")
print("dashscope:", dashscope.__version__, dashscope.__file__)

results = []


def record(name, fn):
    for attempt in range(3):
        try:
            info = fn()
            results.append({"test": name, "ok": True, **info})
            print(f"[OK] {name}: {info}")
            return
        except Exception as e:  # pylint: disable=broad-except
            msg = f"{type(e).__name__}: {e}"
            if attempt < 2 and (
                "429" in msg or "Throttling" in msg or "rate limit" in msg
            ):
                print(f"[RETRY] {name}: throttled, sleep 30s")
                time.sleep(30)
                continue
            traceback.print_exc()
            results.append({"test": name, "ok": False, "error": msg})
            print(f"[FAIL] {name}: {msg}")
            return


llm = DashScope(
    model_name=DashScopeGenerationModels.QWEN_PLUS,
    api_key=KEY,
    max_tokens=64,
)
EXTRA = {"enable_thinking": False}


def check(raw, text):
    # LlamaIndex silently converts non-200 responses to empty text;
    # assert explicitly so throttling fails the smoke instead of passing.
    status = raw.get("status_code") if raw else None
    if status != 200:
        raise RuntimeError(
            f"API status={status} code={raw.get('code')} "
            f"message={raw.get('message')}"
        )
    if not text:
        raise RuntimeError("empty completion text on status 200")


def completion():
    r = llm.complete("Reply with exactly: ok", **EXTRA)
    raw = r.raw or {}
    check(raw, r.text)
    return {"text": r.text[:40], "request_id": raw.get("request_id")}


def stream():
    chunks = list(
        llm.stream_complete("Count from 1 to 3, digits only", **EXTRA)
    )
    raw = chunks[-1].raw or {}
    check(raw, chunks[-1].text)
    return {
        "n_chunks": len(chunks),
        "text": chunks[-1].text[:40],
        "request_id": raw.get("request_id"),
    }


async def _async_completion():
    r = await llm.acomplete("Reply with exactly: ok", **EXTRA)
    raw = r.raw or {}
    check(raw, r.text)
    return {"text": r.text[:40], "request_id": raw.get("request_id")}


async def _async_stream():
    agen = await llm.astream_complete(
        "Count from 1 to 3, digits only", **EXTRA
    )
    chunks = []
    async for c in agen:
        chunks.append(c)
    raw = chunks[-1].raw or {}
    check(raw, chunks[-1].text)
    return {
        "n_chunks": len(chunks),
        "text": chunks[-1].text[:40],
        "request_id": raw.get("request_id"),
    }


record("completion", completion)
record("stream", stream)
record("async_completion", lambda: asyncio.run(_async_completion()))
record("async_stream", lambda: asyncio.run(_async_stream()))

print("RESULT_JSON:" + json.dumps(results, ensure_ascii=False))
sys.exit(0 if all(r["ok"] for r in results) else 1)