---
description: "Official Python SDK for Alibaba Cloud Model Studio (DashScope): typed sync/async client, examples and feature overview."
---
# DashScope Python SDK

<p class="hero-badges" markdown>
[**v{{ sdk_version }}**](release-notes.md){ .hero-badge }
[**Python 3.9+**](#requirements){ .hero-badge }
[**Apache-2.0**](https://github.com/dashscope/dashscope-sdk-python/blob/main/LICENSE){ .hero-badge }
</p>

The `dashscope` SDK is the official Python client for
[Alibaba Cloud Model Studio (Bailian)](https://www.alibabacloud.com/help/en/model-studio/):
chat completions, multimodal understanding, embeddings, reranking, image and
video generation, speech synthesis & recognition, realtime voice, fine-tuning,
agentic RL, managed agents and applications.

<div class="hero-cta" markdown>
[Quickstart](quickstart.md){ .md-button .md-button--primary }
[Get an API key](https://bailian.console.aliyun.com/){ .md-button }
</div>

The dashscope SDK is a typed, resource-style client — `dashscope.Client()` — modeled
on the ergonomics of the OpenAI SDK: one client holds a shared connection pool,
every capability hangs off it as a typed resource, responses are typed objects,
and failures raise exceptions by default.

Migrating existing 1.x code? See [Migrating from 1.x](migration.md).

## Features

<div class="grid cards" markdown>

-   :material-package-variant:{ .lg .middle } **Typed resources**

    ---

    `client.chat`, `client.images`, `client.audio`, … — every capability
    hangs off one client as a typed resource.

-   :material-sync:{ .lg .middle } **Sync & async**

    ---

    `AsyncClient` mirrors the sync surface, so `await` is a drop-in switch.

-   :material-api:{ .lg .middle } **Three protocols**

    ---

    `native`, `openai` and `anthropic` wire protocols on the same client.

-   :material-waveform:{ .lg .middle } **Text-like streaming**

    ---

    Iterate `.text_stream` / `.reasoning_stream` like plain text.

-   :material-stethoscope:{ .lg .middle } **Typed errors & diagnosis**

    ---

    Exceptions carry `code` and `request_id`; opt-in self-diagnosis plus an
    offline dev mock.

-   :material-console:{ .lg .middle } **A real CLI**

    ---

    Script every resource from a shell, or run bare `dashscope` to open the
    [SDK Expert](guides/expert.md) AI assistant (AgenticX).

</div>

The full list: [Features](features.md).

## Requirements

- Python 3.9+ (the optional interactive assistant requires 3.10+).
- A Model Studio API key — create one in the
  [Model Studio console](https://bailian.console.aliyun.com/), then export it:

```shell
export DASHSCOPE_API_KEY="sk-..."
```

## Installation

```shell
pip install -U dashscope
```

The base install covers SDK API calls, the `dashscope` CLI, Agentic RL
job submission and reward/rollout authoring, and the local tokenizer.
The RL function server and OpenTelemetry tracing need
`pip install "dashscope[agentic-rl]"`. Optional extras also configure the
interactive AI assistant, e.g. `pip install "dashscope[expert]"` (see
[SDK Expert](guides/expert.md)).

## Examples

### Create it

```python
import dashscope

client = dashscope.Client()  # reads DASHSCOPE_API_KEY
```

### Run it

=== "Sync"

    ```python
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": "Tell me a joke"}],
    )
    print(resp.output_text)
    print(resp.usage.total_tokens)
    ```

    Or the one-liner: `dashscope.chat("qwen-plus", "Tell me a joke")`.

=== "Async"

    ```python
    import asyncio
    import dashscope

    async def main():
        async with dashscope.AsyncClient() as client:
            resp = await client.chat.completions.create(
                model="qwen-plus",
                messages=[{"role": "user", "content": "Hello!"}],
            )
            print(resp.output_text)

    asyncio.run(main())
    ```

### Stream it

Pass `stream=True` to get a `ChatStream`. The stream is single-pass — pick
one of the two consumption styles; you cannot iterate the deltas first and
call `get_final_message()` afterwards:

=== "Consume deltas"

    ```python
    stream = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": "Write a haiku about the sea"}],
        stream=True,
    )
    for text in stream.text_stream:
        print(text, end="", flush=True)
    ```

=== "Aggregate directly"

    ```python
    stream = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": "Write a haiku about the sea"}],
        stream=True,
    )
    final = stream.get_final_message()  # consumes the whole stream
    print(final.output_text)
    ```

The connection closes automatically when the stream is exhausted; call
`stream.close()` to release it early.

### Talk to it (realtime voice)

`client.audio.live` runs full-duplex voice sessions over WebSocket — see the
[Qwen Live guide](guides/qwen-live-python-sdk.md) for a complete walkthrough.

## Command line (CLI)

Installing the SDK also installs the `dashscope` command. The CLI
covers the main SDK resources, so most capabilities can be scripted
straight from a shell:

```bash
dashscope version                 # print the SDK version
dashscope auth login              # save an API key
dashscope chat create --model qwen-plus --prompt "Hello!"
dashscope -o json ft list         # machine-readable output for scripting
```

It covers chat, multimodal, embeddings, images/videos, audio, files,
fine-tuning, agentic RL and more, with global options for protocol,
region and output format. Running `dashscope` with no arguments starts
the optional interactive AI assistant (`pip install "dashscope[expert]"`).
**The frozen 1.x command tree remains available as `dashscope1`.**
See [Command Line Interface](cli.md).

## AI assistant (SDK Expert)

Bare `dashscope` (or `dashscope expert`) opens **DashScope SDK Expert**, an
AgenticX-powered assistant that answers SDK questions, generates runnable
examples and diagnoses errors right in your terminal. It needs Python 3.10+
and the optional extra:

```bash
pip install -U "dashscope[expert]"
dashscope                                       # interactive assistant
dashscope expert "how do I stream chat output?" # ask once and exit
```

See [SDK Expert (AgenticX)](guides/expert.md) for launch modes, the first-run
expert profile and troubleshooting.

## Protocols

The same call can speak three wire protocols:

```python
client = dashscope.Client(protocol="openai")  # or "native", "anthropic"
```

See [Protocols](reference/protocols.md).

## Errors and diagnosis

Failures raise typed `DashScopeError` subclasses carrying `code`,
`request_id` and the response body; opt-in local diagnosis adds structured
fix guidance on `error.diagnosis`. See [Errors](reference/errors.md) and
[Devkit](reference/devkit.md).

## Legacy 1.x

The complete 1.x surface still works from its historical import paths
(`from dashscope import Generation`), implemented by frozen facades.
See [Legacy 1.x](reference/legacy.md).

## Dependencies

The base install pulls in `requests`, `aiohttp`, `httpx` + `httpx-sse`,
`websocket-client`, `pydantic` (v2), `tenacity`, `tiktoken`, and `typer` +
`rich` for the CLI. Optional assistant extras are listed under
[Installation](#installation).

## License

This project is licensed under the
[Apache License 2.0](https://github.com/dashscope/dashscope-sdk-python/blob/main/LICENSE).