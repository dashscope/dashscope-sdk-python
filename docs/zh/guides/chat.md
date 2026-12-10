---
description: "用 Python SDK 完成对话补全、流式消费和多轮工具调用。"
---
# 对话与流式

[配置 API Key](../quickstart.md) 后，用 `client.chat.completions.create()` 调用对话模型。传入 `system` 和 `user` 消息，非流式结果可从 `output_text` 读取。需要继续多轮对话时，由应用把助手回复保留在消息历史中。

```python
from dashscope import Client

messages = [
    {"role": "system", "content": "请用一句话回答。"},
    {"role": "user", "content": "树叶为什么会变色？"},
]
with Client() as client:
    stream = client.chat.completions.create(
        model="qwen-plus", messages=messages, stream=True,
    )
    for text in stream.text_stream:
        print(text, end="", flush=True)
    print()
```

## 选择流式消费方式

- 用 `text_stream` 逐段显示回答；模型提供推理文本时，可用 `reasoning_stream` 单独消费推理文本。
- 需要一个包含用量与工具调用的类型化结果时，改用 `get_final_message()`。**同一个流只能消费一次**，不要先遍历文本再聚合。
- 建流前部分连接失败可以重试；开始迭代后中断，不会自动续传。见[错误与诊断](errors.md)。

## 接入工具

用 `tools` 声明模型可请求的函数。应用负责验证参数、只执行允许的函数，再以 `tool` 消息返回结果，并设置对应的 `tool_call_id`。建议限制最大轮数。[完整工具调用循环](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/tool_call_loop.py)演示每轮如何追加消息历史。

??? example "完整示例：chat.py"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/chat.py"
    ```

参数、返回类型及传输选项见[对话 API](../reference/chat.md)与[协议适配器](../reference/protocols.md)。

## Qwen-MT 文本翻译

使用 `Client(protocol="openai")`，在 `extra_body["translation_options"]` 中设置源语种、目标语种及可选术语表。该字段在兼容请求体的顶层，不要塞进消息或原生 `parameters`。程序使用 `AsyncClient` 时，调用相同参数并 `await`。

??? example "完整示例：带术语的文本翻译"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/translate_text.py"
    ```

## Qwen-Deep-Research 阶段流

用北京地域的原生 `chat.completions.create(stream=True, incremental_output=True)`。逐帧读取 `chunk.delta`：`phase` 和 `status` 是服务端扩展字段，`content` 是正文增量。示例只执行一轮；如果模型反问，人工确认后显式传回 `--clarification` 与 `--answer`。

??? example "完整示例：深度研究阶段流"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/deep_research.py"
    ```

## 使用通义模型识别意图

`tongyi-intent-detect-v3` 走 OpenAI 兼容 Chat Completions。在系统消息中描述意图识别要求和允许的工具或类别。模型可能把 `<tool_call>` 等标签作为**文本**放在消息内容里，不是 Chat 的结构化 `tool_calls`。应用应将其视为不可信输出，先用白名单和参数结构校验，再决定是否执行后续操作。

```python
from dashscope import Client

with Client(protocol="openai") as client:
    result = client.chat.completions.create(
        model="tongyi-intent-detect-v3",
        messages=[
            {"role": "system", "content": "将请求分为账单或技术类。Response in INTENT_MODE."},
            {"role": "user", "content": "我的文件上传失败了。"},
        ],
    )
    print(result.choices[0].message.content)
```

`AsyncClient` 使用相同参数并加 `await`。旧模型 `opennlu-v1` 仍走独立的兼容入口 `dashscope.Understanding.call(...)`，不是这个 Chat 模型，也不走 `client.decision`。
