# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Real-call smoke: langchain-community ChatTongyi on the candidate SDK."""

import json
import os
import sys
import time
import traceback

import dashscope
from langchain_community.chat_models import ChatTongyi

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


def completion():
    chat = ChatTongyi(
        model="qwen-plus", dashscope_api_key=KEY, max_tokens=64
    )
    r = chat.invoke("Reply with exactly: ok")
    return {
        "text": str(r.content)[:40],
        "response_metadata": r.response_metadata,
    }


def stream():
    chat = ChatTongyi(
        model="qwen-plus",
        dashscope_api_key=KEY,
        max_tokens=64,
        streaming=True,
    )
    chunks = list(chat.stream("Count from 1 to 3, digits only"))
    text = "".join(str(c.content) for c in chunks)
    return {"n_chunks": len(chunks), "text": text[:40]}


record("completion", completion)
record("stream", stream)

print("RESULT_JSON:" + json.dumps(results, ensure_ascii=False, default=str))
sys.exit(0 if all(r["ok"] for r in results) else 1)