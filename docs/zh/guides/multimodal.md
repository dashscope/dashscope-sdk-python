---
description: "在一条消息中传入图像和文本，读取多模态回答并排查媒体输入问题。"
---
# 多模态

当模型需要理解图像等媒体时，使用 `client.multimodal.chat.create()`。与普通文本对话不同，`content` 是片段列表，可以在同一条用户消息中同时传入图片和问题。

```python
from dashscope import Client

image_url = "https://example.com/photo.jpg"  # 换成服务可访问的图片。
with Client() as client:
    result = client.multimodal.chat.create(
        model="qwen-vl-plus",
        messages=[{"role": "user", "content": [
            {"image": image_url},
            {"text": "图中有什么？"},
        ]}],
    )
    print(result.output_text)
```

## 排查输入与输出

- 图片 URL 必须能被服务访问，不只是能在本地浏览器打开。媒体报错时先检查权限、过期时间、格式和大小。
- 选用支持所传入媒体类型的模型。若任务是**生成**图像或视频，走[图像与视频](images-videos.md)中的资源。
- 设置 `stream=True` 后可用 `text_stream` 读取文本增量。调试消息结构时，先用非流式请求验证输入。

??? example "完整示例：multimodal_chat.py"
    ```python
    --8<-- "examples/01_atomic_capabilities/multimodal_vision/multimodal_chat.py"
    ```

媒体及响应类型见[客户端资源参考](../reference/resources.md)。

## Qwen-OCR 文档与表格识别

原生 `multimodal.chat.create()` 将任务放在 `parameters["ocr_options"]`；`enable_rotate` 是原生图片部件上的布尔选项，不是任务参数。使用兼容 `responses.create()` 时，改用顶层 `ocr_options=OcrOptions(task="document_parsing")` 和 `input_image`，不要把原生参数嵌套照搬过去。

??? example "完整示例：原生 Qwen-OCR"
    ```python
    --8<-- "examples/01_atomic_capabilities/multimodal_vision/ocr.py"
    ```
