---
description: "生成图像和视频，保存任务 ID 并恢复轮询，避免重复提交。"
---
# 图像与视频

用 `client.images` 或 `client.videos` **生成**媒体；用[多模态对话](multimodal.md)**理解**媒体。两个生成资源都支持一步生成，以及分开提交、查询和等待。部分图像模型的一步生成是同步 HTTP 请求：即使结果包装为 `Job`，也没有可轮询的任务 ID。

| 需求 | 调用 |
| --- | --- |
| 只需要最终生成结果 | `images.generate(...)` / `videos.generate(...)` |
| 需要任务 ID，稍后查询或交给另一进程等待 | 显式用 `jobs.create(...)` 并保存 `task_id`，之后调用 `jobs.fetch(task_id)` 或 `jobs.wait(task_id)` |

```python
from dashscope import Client

with Client() as client:
    job = client.images.generate(
        model="wan2.2-t2i-flash", prompt="用水墨画描绘一个山村",
    )
    if job.succeeded:
        print(job.image_urls)
    else:
        print(job.output)
```

后台任务提交后立即保存任务 ID。本地轮询中断不等于云端停止生成，先查原任务，不要直接重提。确认 `succeeded` 再取结果（图像用 `image_urls`，视频用 `video_url`）；需要长期留存时将产物下载到自己的存储。

[图像示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/images.py)和[视频示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/videos.py)均演示两种方式，运行完整脚本会提交多个云端任务。任务与输出类型见[资源 API](../reference/resources.md)。
