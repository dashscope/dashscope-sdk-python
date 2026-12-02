---
description: "Generate images and videos, save a task ID, and resume polling instead of submitting duplicate work."
---
# Images and videos

Use `client.images` or `client.videos` to **generate** media; use [multimodal chat](multimodal.md) to **understand** it. Both generation resources support a short `generate()` path and a separate submit/inspect/wait path. For some image models, `generate()` is a synchronous HTTP request: it returns a `Job` wrapper, but there is no task ID to poll.

| Need | Call |
| --- | --- |
| Get only the final generation result | `images.generate(...)` / `videos.generate(...)` |
| Get a task ID to query later or hand to another worker | Explicitly call `jobs.create(...)`, save the `task_id`, then call `jobs.fetch(task_id)` or `jobs.wait(task_id)` |

```python
from dashscope import Client

with Client() as client:
    job = client.images.generate(
        model="wan2.2-t2i-flash", prompt="An ink painting of a mountain village",
    )
    if job.succeeded:
        print(job.image_urls)
    else:
        print(job.output)
```

For background jobs, persist the task ID immediately. A local poll interruption does not mean the service stopped generating; inspect that task instead of resubmitting. Check `succeeded` before reading the result (`image_urls` for images, `video_url` for videos), and download it if you need to retain it independently of the service URL.

Run [images.py](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/images.py) or [videos.py](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/videos.py) for both flows; each full script submits more than one cloud task. See [resource API](../reference/resources.md) for task and output types.
