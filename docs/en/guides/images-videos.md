---
description: "Generate images and videos, save a task ID, and resume polling instead of submitting duplicate work."
---
# Images and videos

Use `client.images` or `client.videos` to **generate** media; use [multimodal chat](multimodal.md) to **understand** it. Both generation resources support a short `generate()` path and a separate submit/inspect/wait path. For some image models, `generate()` is a synchronous HTTP request: it returns a `Job` wrapper, but there is no task ID to poll.

| Need | Call |
| --- | --- |
| Get only the final generation result | `images.generate(...)` / `videos.generate(...)` |
| Get a task ID to query later or hand to another worker | Explicitly call `jobs.create(...)`, save the `task_id`, then call `jobs.fetch(task_id)` or `jobs.wait(task_id)` |

### Model routing

- For HappyHorse 1.0/1.1 image-to-video and HappyWan, `image_url=` is shorthand for a `first_frame` item. Pass `media=` for last frames or reference audio and video. HappyWan requires a workspace-specific endpoint. With `parameters={"return_last_frame": True}`, read the returned frame from `job.last_frame_url`.
- For Wan 3.0 (`wan3.0-video` / `wan3.0-video-prime`), `image_url=` adds a `first_frame`. Pass `last_frame` in `media=` when needed, or omit media for text-to-video. For `vidu/viduq2-pro-fast_img2video`, `image_url=` instead adds an `image` item, not `first_frame`.
- For PixVerse v6, use `pixverse/pixverse-v6-t2v` with a prompt, `pixverse/pixverse-v6-it2v` with `image_url=`, or `pixverse/pixverse-v6-kf2v` with `image_url=` for the first frame and `media=[{"type": "last_frame", "url": ...}]` for the last. For `pixverse/pixverse-v6-r2v`, pass multiple `{"type": "image_url", "url": ...}` items in `media=`. All four use the same video task API.
- Qwen image generation/editing returns directly from `images.generate()`; use `images.jobs.create()` for a task ID. For the official Vidu model `vidu/vidu-image_reference2image`, `generate()` submits and polls. Both accept `image_urls=` for reference images.
- Qwen image translation, Wan 2.5 / older image editing, and erasure use a separate edit endpoint. Use `image_urls=` for input images and `extra_input=` for language or mask fields. `qwen-mt-image-2.0` returns directly from `generate()`; the older `qwen-mt-image` submits a task and polls. Use `jobs.create()` for a task ID with either model.
- Older Wan keyframe models (`wan2.1-kf2v-plus`, `wan2.2-kf2v-flash`) use a separate task endpoint. Pass `image_url=` for the first frame and `extra_input={"last_frame_url": url}` for the last; these models use flat frame fields, not `media`. For Wan 2.6 reference generation pass `extra_input={"reference_urls": [...]}`. For Wan 2.1 VACE, pass `function=` and the matching fields in `extra_input` (for example, `ref_images_url` for `image_reference`).
- Wan Animate, video replacement, digital-human generation, and VideoRetalk use `videos.jobs.create()`, with `audio_url` or `video_url` in `extra_input` as applicable. For VideoRetalk, `image_url=` specifies the reference face. `videos.detect_face(image_url)` checks a digital-human input image without creating a task.

The HappyHorse example defaults to text-to-video. For references, pass `--mode reference --reference-image <URL>` (repeat the flag to match `[Image 1]`, `[Image 2]`, and so on). For editing, pass `--mode edit --video-url <URL> --prompt "…"` and optionally add references. The example submits once, prints the task ID, and then polls.

??? example "HappyHorse text-to-video, reference generation, and editing"
    ```python
    --8<-- "examples/01_atomic_capabilities/image_video_synthesis/happyhorse.py"
    ```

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

## Upload a local file for model input

`client.uploads.upload(file="./photo.png", model="qwen-image-3.0-pro")` returns a temporary `oss://` URL for a compatible model input. On `AsyncClient`, await the same method. Upload and inference should use the same model, region, and workspace. Pass the URL to an SDK input that supports OSS resolution (for example, `images.generate(..., image_urls=[url])`). It is not a public download URL or a `client.files` file ID. Use your own durable storage for production assets.

## OpenAI-compatible image generation and editing

`client.images.generate_openai(model="qwen-image-3.0-pro", prompt="Ink-painted village", response_format="url")` calls `/images/generations` and returns results in `result.data`. The same method on `AsyncClient` is awaitable. Edit a reference with `image=` (HTTP(S) URL or image data URI); the SDK does not read local files here. Use `response_format="b64_json"` for base64 output and `extra_body` for Model Studio extensions such as `watermark`. This method returns no task ID and does not retry by default. Native `images.generate()` and `images.jobs` are unchanged.

The default is the workspace's `/compatible-mode/v1` root. If you set `base_url` explicitly, use the full compatible service root.
