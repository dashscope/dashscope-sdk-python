---
description: "Send chat messages, consume a stream, and implement a tool-call loop with the Python SDK."
---
# Chat and streaming

After [setting an API key](../quickstart.md), use `client.chat.completions.create()` for chat. Provide `system` and `user` messages, then read `output_text`; keep the assistant reply in your message history if you want to continue the conversation.

```python
from dashscope import Client

messages = [
    {"role": "system", "content": "Answer in one sentence."},
    {"role": "user", "content": "Why do leaves change color?"},
]
with Client() as client:
    stream = client.chat.completions.create(
        model="qwen-plus", messages=messages, stream=True,
    )
    for text in stream.text_stream:
        print(text, end="", flush=True)
    print()
```

## Choose how to consume the stream

- Use `text_stream` to display incremental answer text, or `reasoning_stream` for reasoning text when the model provides it.
- Use `get_final_message()` **instead of** iterating the same stream when you need a single typed response with usage and tool calls. A stream is consumed once.
- A connection can be retried while opening the stream; an interruption during iteration is not automatically resumed. See [errors and diagnosis](errors.md).

## Add tools

Pass `tools` to describe functions the model may request. Your application validates the arguments, executes only allowed functions, and appends each result as a `tool` message using the matching `tool_call_id`. Cap the number of rounds. The full [tool-call loop](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/tool_call_loop.py) shows how to preserve the conversation history across rounds.

??? example "Full example: chat.py"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/chat.py"
    ```

See the [Chat API](../reference/chat.md) and [protocol adapters](../reference/protocols.md) for options and supported transports.

## Translate text with Qwen-MT

Use `Client(protocol="openai")` and put the source, target, and optional glossary in `extra_body["translation_options"]`. This is a top-level compatible-mode field, not a message field or a native `parameters` member. Use the same arguments with `AsyncClient` and `await`.

??? example "Full example: translate text with a glossary"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/translate_text.py"
    ```

## Follow Qwen-Deep-Research phases

Use native `chat.completions.create(stream=True, incremental_output=True)` in the Beijing region. Read each `chunk.delta`: `phase` and `status` are service extensions, and `content` is incremental text. The example runs one turn; review any clarification and pass it back explicitly with `--clarification` and `--answer`.

??? example "Full example: stream research phases"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/deep_research.py"
    ```

## Detect intent with Tongyi

`tongyi-intent-detect-v3` uses OpenAI-compatible Chat Completions. Put the intent instructions and allowed tools or categories in the system message. The model may return tags such as `<tool_call>` as **text** in the message content; these are not structured Chat `tool_calls`. Treat the content as untrusted, and validate it against an allowlist and an argument schema before any downstream action.

```python
from dashscope import Client

with Client(protocol="openai") as client:
    result = client.chat.completions.create(
        model="tongyi-intent-detect-v3",
        messages=[
            {"role": "system", "content": "Classify the request as billing or technical. Response in INTENT_MODE."},
            {"role": "user", "content": "My upload failed."},
        ],
    )
    print(result.choices[0].message.content)
```

Use the same call with `AsyncClient` and `await`. The older `opennlu-v1` uses the separate legacy `dashscope.Understanding.call(...)` API; it is not this Chat model or `client.decision`.
