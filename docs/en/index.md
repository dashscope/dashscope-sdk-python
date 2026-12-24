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
[Explore examples](examples.md){ .md-button }
[Get an API key](https://bailian.console.aliyun.com/){ .md-button }
</div>

The dashscope SDK is a typed, resource-style client — `dashscope.Client()` — modeled
on the ergonomics of the OpenAI SDK: one client holds a shared connection pool,
every capability hangs off it as a typed resource, responses are typed objects,
and failures raise exceptions by default.

Migrating existing 1.x code? See [Migrating from 1.x](migration.md).

## Architecture: data plane and control plane

The SDK is split into two planes with separate clients, endpoints and
credentials. Most users only ever touch the data plane.

| | Data plane (inference) | Control plane (management) |
|---|---|---|
| Client | `dashscope.Client` / `AsyncClient` | `dashscope.management.ManagementClient` / `AsyncManagementClient` |
| Credentials | DashScope API key (`Authorization: Bearer …`) | Alibaba Cloud RAM AccessKey / STS, ACS3-HMAC-SHA256 signed |
| Endpoint | `https://{workspace}.{region}.maas.aliyuncs.com` (or the shared `dashscope.aliyuncs.com` gateway) | `https://modelstudio.{region}.aliyuncs.com` |
| Install | `pip install dashscope` | `pip install 'dashscope[management]'` |
| Surface | Model calls and every resource under `client.*` — `chat`, `multimodal`, `embeddings`, `audio`, `images`, `videos`, `files`, `models`, `fine_tunes` (incl. `compress`), `deployments`, `batches`, `batch_chat`, `responses`, `conversations`, `messages`, `apps` | Read-only: `workspaces`, `api_keys`, `billing`, `token_plan` |

Data-plane resources hang off one `Client` as typed sub-resources; sync and
async share the same surface. `client.models.limits` and
`client.models.permissions` answer "what can *this API key* use" within its
own workspace; `Models.is_available(model)` checks whether a model is served
by this client's region. The control plane answers account-level questions
— which workspaces exist, which keys were issued, what the bill is — and
never carries inference traffic.

On top of the data plane sit two application sub-packages with their own
entry points — `dashscope.applications.agentstudio` (managed agents) and
`dashscope.applications.finetune` (agentic RL) — plus `RegionRouter`, which
only *discovers* which regions serve a model across regional clients you
supply explicitly.

See [Client & Configuration](reference/client.md),
[Management (RAM OpenAPI)](reference/management.md) and
[Cross-Region Discovery](reference/region-router.md).

## Features

<div class="grid cards" markdown>

-   :material-package-variant:{ .lg .middle } **Typed resources**

    ---

    `client.chat`, `client.images`, `client.audio`, … — every capability
    hangs off one client as a typed resource.

-   :material-sync:{ .lg .middle } **Sync & async**

    ---

    Await supported HTTP operations with `AsyncClient`. Duplex WebSocket voice sessions remain sync-only.

-   :material-api:{ .lg .middle } **Three chat protocols**

    ---

    Chat completions can use the `native`, `openai`, or `anthropic` protocol adapter.

-   :material-database-outline:{ .lg .middle } **Batch & stateful APIs**

    ---

    File-input `batches`, queued `batch_chat`, stored `responses` with
    server-side `conversations` history, and `messages` with native
    Anthropic content blocks.

-   :material-earth:{ .lg .middle } **Control plane & discovery**

    ---

    Read-only `ManagementClient` (workspaces / API keys / billing /
    TokenPlan, RAM credentials) and `RegionRouter` for explicit
    cross-region model discovery.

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

## Protocols and transport { #protocols }

Choose one of three protocol adapters for `client.chat.completions` with `protocol=`. Non-streaming chat uses HTTP/JSON, and streaming chat returns SSE:

```python
client = dashscope.Client(protocol="openai")  # or "native", "anthropic"
```

Duplex realtime voice uses WebSocket. Choose the appropriate audio resource; the chat `protocol=` setting does not select an audio protocol. See [Protocols and transport](reference/protocols.md) and the [Audio guide](guides/audio.md).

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
