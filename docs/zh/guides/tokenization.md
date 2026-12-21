---
description: "按需要选择服务端 Token 计数或本地 Qwen 分词，控制上下文预算。"
---
# 分词器

需要按指定模型在服务端统计输入时，用 `client.tokenization.count()`。纯文本传 `prompt=`，聊天历史传 `messages=`。按实际打算发送的消息统计，并为输出留出空间。

??? example "完整示例：tokenization.py"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/tokenization.py"
    ```

## 本地估算上下文预算

用本地 Qwen 分词器裁剪候选上下文，避免每个片段都请求服务端：

```python
from dashscope import get_tokenizer

tokenizer = get_tokenizer("qwen-plus")
print(len(tokenizer.encode("这段上下文占多少 Token？")))
```

首次使用可能下载词表。要全程离线，预先准备兼容词表文件，并将 `DASHSCOPE_QWEN_VOCAB` 指向它。本地纯文本计数不能替代完整消息在服务端的计数，也不等同于推理后返回的实际 `usage`。

见[资源 API](../reference/resources.md)和[示例中心](../examples.md)的 RAG 场景，了解如何把计数用于上下文裁剪。
