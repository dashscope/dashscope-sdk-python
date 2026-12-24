---
description: "Send images and text together, read multimodal output, and debug media input errors."
---
# Multimodal

Use `client.multimodal.chat.create()` when a model must inspect media as well as text. Unlike plain text chat, `content` is a list of parts; the same user message can contain both the image and a question.

```python
from dashscope import Client

image_url = "https://example.com/photo.jpg"  # Replace with a reachable image.
with Client() as client:
    result = client.multimodal.chat.create(
        model="qwen-vl-plus",
        messages=[{"role": "user", "content": [
            {"image": image_url},
            {"text": "What is in the image?"},
        ]}],
    )
    print(result.output_text)
```

## Input and output checks

- A URL must be readable by the service, not just by your browser. Check access, expiry, format and size before retrying media errors.
- Choose a model that accepts each input part you send. For image or video **generation**, use the [generation resources](images-videos.md) rather than this example.
- Set `stream=True` and consume `text_stream` for incremental text. Start with a non-streaming call when debugging the input shape.

??? example "Full example: multimodal_chat.py"
    ```python
    --8<-- "examples/01_atomic_capabilities/multimodal_vision/multimodal_chat.py"
    ```

See [client resources](../reference/resources.md) for media and response types.

## Read documents and tables with Qwen-OCR

Native `multimodal.chat.create()` takes the task in `parameters["ocr_options"]`. `enable_rotate` is a boolean on the native image part, not a task parameter. With compatible `responses.create()`, use top-level `ocr_options=OcrOptions(task="document_parsing")` and an `input_image` item instead of the native nesting.

??? example "Full example: native Qwen-OCR"
    ```python
    --8<-- "examples/01_atomic_capabilities/multimodal_vision/ocr.py"
    ```
