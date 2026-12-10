---
description: "生成图像和视频，保存任务 ID 并恢复轮询，避免重复提交。"
---
# 图像与视频

用 `client.images` 或 `client.videos` **生成**媒体；用[多模态对话](multimodal.md)**理解**媒体。两个生成资源都支持一步生成，以及分开提交、查询和等待。部分图像模型的一步生成是同步 HTTP 请求：即使结果包装为 `Job`，也没有可轮询的任务 ID。

| 需求 | 调用 |
| --- | --- |
| 只需要最终生成结果 | `images.generate(...)` / `videos.generate(...)` |
| 需要任务 ID，稍后查询或交给另一进程等待 | 显式用 `jobs.create(...)` 并保存 `task_id`，之后调用 `jobs.fetch(task_id)` 或 `jobs.wait(task_id)` |

### 模型路由

- HappyHorse 1.0/1.1 图生视频和 HappyWan：`image_url=` 是 `media` 首帧的简写；需要尾帧或参考音视频时传显式 `media`。HappyWan 使用业务空间专属域名；指定 `parameters={"return_last_frame": True}` 后，可从 `job.last_frame_url` 读取返回的尾帧。
- 万相 3.0（`wan3.0-video` / `wan3.0-video-prime`）的 `image_url=` 映射为 `first_frame`，可在 `media=` 里附加 `last_frame`，也支持纯文本。Vidu `vidu/viduq2-pro-fast_img2video` 的同一简写映射为 `image`，不要传 `first_frame`。
- 爱诗 PixVerse v6 共用视频任务 API：`pixverse/pixverse-v6-t2v` 传提示词；`pixverse/pixverse-v6-it2v` 传 `image_url=`；`pixverse/pixverse-v6-kf2v` 用 `image_url=` 传首帧、在 `media=` 里传 `last_frame`；`pixverse/pixverse-v6-r2v` 用 `media=` 传多张参考图，每项为 `{"type": "image_url", "url": ...}`。
- 千问图像生成与编辑：`images.generate()` 直接返回结果；需要任务 ID 时用 `images.jobs.create()`。Vidu 官方模型 `vidu/vidu-image_reference2image` 的 `generate()` 则会提交再轮询。两者都使用 `image_urls=` 传参考图。
- 千问图像翻译、万相 2.5 / 早期图像编辑和擦除补全走独立编辑路由。用 `image_urls=` 传输入图，语言、遮罩等专用字段用 `extra_input=`；`qwen-mt-image-2.0` 的 `generate()` 直接返回，旧版 `qwen-mt-image` 则提交并轮询；两者都可以用 `jobs.create()` 获取任务 ID。
- 早期万相首尾帧模型（`wan2.1-kf2v-plus`、`wan2.2-kf2v-flash`）走独立任务端点。用 `image_url=` 传首帧、`extra_input={"last_frame_url": url}` 传尾帧；请求使用扁平字段，不用 `media`。万相 2.6 参考生视频可用 `extra_input={"reference_urls": [...]}`；万相 2.1 VACE 传 `function=` 和对应的 `extra_input` 字段，例如 `image_reference` 使用 `ref_images_url`。
- 万相图生动作、视频换人、数字人和 VideoRetalk 沿用 `videos.jobs.create()`，音视频素材放入 `extra_input` 的 `audio_url` / `video_url`。VideoRetalk 可用 `image_url=` 指定参考人脸。数字人图像检测使用独立的 `videos.detect_face(image_url)`，不创建任务。

HappyHorse 示例默认提交文生视频。参考生视频用 `--mode reference --reference-image <URL>`（可重复传图，顺序与 `[Image 1]` 等指代一致）；编辑用 `--mode edit --video-url <URL> --prompt "…"`，可附参考图。每次只提交一次，打印任务 ID 后再轮询。

??? example "HappyHorse 文生、参考生视频和编辑"
    ```python
    --8<-- "examples/01_atomic_capabilities/image_video_synthesis/happyhorse.py"
    ```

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

## 上传本地文件作为模型输入

`client.uploads.upload(file="./photo.png", model="qwen-image-3.0-pro")` 返回供模型使用的临时 `oss://` URL。`AsyncClient` 用法相同，需加 `await`。上传与模型调用应使用相同的模型、地域与工作空间。把 URL 传给支持 OSS 解析的 SDK 参数，例如 `images.generate(..., image_urls=[url])`。这不是公开下载链接，也不是 `client.files` 的文件 ID；生产素材请使用自己的持久存储。

## OpenAI 兼容图像生成和编辑

`client.images.generate_openai(model="qwen-image-3.0-pro", prompt="水墨山村", response_format="url")` 调用 `/images/generations`，从 `result.data` 读取结果；`AsyncClient` 提供同名异步方法。传 `image=`（HTTP(S) URL 或图像 data URI）可编辑参考图，不会读本地文件。`response_format="b64_json"` 返回 Base64 字符串；`extra_body` 可传 `watermark` 等百炼扩展。该方法不返回任务、不默认重试；原生 `images.generate()` 和 `images.jobs` 不变。

默认使用工作空间的 `/compatible-mode/v1` 根地址。若显式设置 `base_url`，请提供兼容接口的完整根地址。
