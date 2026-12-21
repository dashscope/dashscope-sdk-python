---
description: "复用 AsyncClient、异步消费流，并区分异步 HTTP 与仅同步的语音会话。"
---
# 异步客户端

在异步 Web 服务等已有事件循环的环境中使用 `AsyncClient`。并发请求共享客户端，服务关闭时 `await client.aclose()`；独立脚本也可以用 `async with` 管理生命周期。`asyncio.run()` 只用于没有运行中事件循环的脚本入口。

```python
import asyncio
from dashscope import AsyncClient


async def main():
    async with AsyncClient() as client:
        stream = await client.chat.completions.create(
            model="qwen-plus",
            messages=[{"role": "user", "content": "用一句话解释异步。"}],
            stream=True,
        )
        async for text in stream.text_stream:
            print(text, end="", flush=True)
        print()


asyncio.run(main())
```

## 并发与能力边界

- 先 `await` 请求，再用 `async for` 消费 SSE。单次消费、流中断处理见[对话与流式](chat.md)。
- 多个独立请求可共用客户端，用 `asyncio.Semaphore` 等约束并发。无上限地发起请求容易碰到服务限流，也会占满本地连接池。
- 双工语音 WebSocket 会话（含 Qwen Live）**仅同步**。需要异步语音时，选择 HTTP TTS、批量转写等已有异步接口的操作，见[语音指南](audio.md)和[客户端 API](../reference/client.md)。
