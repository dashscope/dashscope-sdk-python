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

## 统一查询异步任务

如果只保存了任务 ID，不需要知道最初由图像、视频还是其他原生资源提交。用相同地域和工作空间的客户端查询；`fetch` 获取一次快照，`list` 按条件分页，`wait` 轮询直到任务结束。

```python
async def inspect_tasks(client, task_id):
    snapshot = await client.jobs.fetch(task_id)
    page = await client.jobs.list(status="RUNNING", page_size=10)
    print(snapshot.status, [task.task_id for task in page.tasks])
    if not snapshot.finished and not snapshot.is_error:
        snapshot = await client.jobs.wait(snapshot, timeout=300)
    return snapshot
```

同步 `Client` 使用相同的方法，不加 `await`。创建和取消仍在原资源的 `.jobs` 上；兼容 Batch、模型调优和压缩有各自的查询入口。

??? example "async_task_query.py（同步统一任务查询）"
    ```python
    --8<-- "examples/02_advanced_engineering/async_task_query.py"
    ```

## 用任务通知减少轮询

EventBridge 可将任务完成事件投递给配置好的 HTTP 接收端或 RocketMQ。这不是 `jobs.create()` 的 `callback_url` 参数，SDK 也不配置事件规则。应用先验证投递来源并去重，再与提交时保存的任务 ID、地域和工作空间匹配。通知仅作为唤醒信号，查询真实结果时，用 `await client.jobs.fetch(已保存的任务ID)` 和提交时的客户端配置，不从消息里选取 URL 或凭证。

下面的示例只解析已保存的 JSON，不安装消息消费者、不访问网络。

??? example "async_task_event.py"
    ```python
    --8<-- "examples/02_advanced_engineering/async_task_event.py"
    ```
