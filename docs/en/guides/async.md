---
description: "Reuse an AsyncClient, consume SSE with async for, and distinguish async HTTP from sync-only voice sessions."
---
# Async client

Use `AsyncClient` in an existing event loop, such as an async web service. Reuse one client across requests and close it at shutdown with `await client.aclose()`, or manage its lifetime with `async with`. `asyncio.run()` is only for the top-level entry point of a standalone script.

```python
import asyncio
from dashscope import AsyncClient


async def main():
    async with AsyncClient() as client:
        stream = await client.chat.completions.create(
            model="qwen-plus",
            messages=[{"role": "user", "content": "Explain async in one sentence."}],
            stream=True,
        )
        async for text in stream.text_stream:
            print(text, end="", flush=True)
        print()


asyncio.run(main())
```

## Concurrency and limits

- Await the request, then use `async for` on SSE output. See [chat and streaming](chat.md) for single-consumption and interruption behavior.
- For many independent requests, reuse the client and bound concurrency (for example, with `asyncio.Semaphore`). Unbounded fan-out can hit rate limits and exhaust the local connection pool.
- Duplex voice WebSocket sessions (including Qwen Live) are **sync-only**. For async speech, choose supported HTTP operations, such as HTTP TTS or batch transcription. See the [audio guide](audio.md) and [client API](../reference/client.md).

## Use task notifications to reduce polling

EventBridge can deliver completion events to a configured HTTP receiver or RocketMQ. This is not a `callback_url` argument to `jobs.create()`; the SDK does not configure event rules. Authenticate and deduplicate delivery, then match it to the task ID, region, and workspace saved at submission. Treat the notification as a wake-up signal. Use the original resource’s `jobs.fetch(saved_task_id)` with the submission client configuration; never take an endpoint or credentials from the event.

This example inspects a saved JSON event without installing a message consumer or making network calls.

??? example "async_task_event.py"
    ```python
    --8<-- "examples/02_advanced_engineering/async_task_event.py"
    ```
