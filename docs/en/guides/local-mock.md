---
description: "Run Python SDK code without cloud calls, and choose between static, replay, and injected test transports."
---
# Local mock debugging

Start with a small offline example (no API key or network request required). From the root of a checkout where the [SDK is installed](../examples.md), run:

```bash
python examples/02_advanced_engineering/local_mock_debugging.py
```

The example injects an `httpx.MockTransport` into `Client(http_client=...)`. It checks that a success response is parsed, that a bad request raises a typed exception, and that `raise_on_error=False` returns an error response instead. Use this approach for deterministic tests with your own payloads and status codes.

## Pick a mock mode

| Goal | Setup | Boundary |
| --- | --- | --- |
| Smoke-test chat or multimodal parsing without a fixture | `dashscope.enable_dev_mock("static")` | Synthetic chat/multimodal only; not a simulation of tools or jobs. |
| Replay a captured HTTP exchange offline | `dashscope.enable_dev_mock("replay", "fixture.jsonl")` | A missing match raises `DevMockMiss`; no network fallback. |
| Capture a real HTTP exchange for a fixture | `dashscope.enable_dev_mock("record", "fixture.jsonl")` | Sends actual requests and may incur charges. |
| Control the response for a single test client | `httpx.MockTransport` | Your handler supplies the response; no SDK-wide switch. |

The dev mock switch is process-wide. Reset it with `disable_dev_mock()` in `finally` when enabling it from code. It does not intercept WebSocket audio. Before sharing a fixture, review it for secrets or sensitive content; the redactor does not alter raw SSE or binary payloads. See the [devkit reference](../reference/devkit.md) for fixture and redaction details.

Sandbox signed uploads (`template_files.prepare_upload` and `upload_content`) are disabled in all DevKit mock modes. This keeps signed URLs out of fixtures and prevents offline replay from sending a real PUT. Use an injected `httpx.MockTransport` to test this workflow.
