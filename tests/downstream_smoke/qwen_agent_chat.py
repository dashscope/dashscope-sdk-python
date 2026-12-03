# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Real-call smoke: qwen-agent on the candidate SDK.

Covers the default raw-HTTP path plus both SDK paths (use_raw_api=False),
which are the ones that exercise dashscope internals.
"""

import json
import os
import sys
import time
import traceback

import dashscope
from qwen_agent.llm import get_chat_model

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


MSGS = [{"role": "user", "content": "Reply with exactly: ok"}]
COUNT = [{"role": "user", "content": "Count from 1 to 3, digits only"}]


def make_llm(raw):
    cfg = {"max_tokens": 64}
    if raw is not None:
        cfg["use_raw_api"] = raw
    return get_chat_model(
        {"model": "qwen-plus", "api_key": KEY, "generate_cfg": cfg}
    )


def raw_stream():
    llm = make_llm(None)
    last = None
    n = 0
    for resp in llm.chat(messages=COUNT, stream=True):
        last = resp
        n += 1
    return {"n_updates": n, "text": str(last[-1]["content"])[:40]}


def sdk_completion():
    llm = make_llm(False)
    out = list(llm.chat(messages=MSGS, stream=False))
    return {"text": str(out[-1]["content"])[:40]}


def sdk_stream():
    llm = make_llm(False)
    last = None
    n = 0
    for resp in llm.chat(messages=COUNT, stream=True):
        last = resp
        n += 1
    return {"n_updates": n, "text": str(last[-1]["content"])[:40]}


record("raw_api_stream (default)", raw_stream)
record("sdk_completion (use_raw_api=False)", sdk_completion)
record("sdk_stream (use_raw_api=False)", sdk_stream)

print("RESULT_JSON:" + json.dumps(results, ensure_ascii=False, default=str))
sys.exit(0 if all(r["ok"] for r in results) else 1)