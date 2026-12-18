---
description: "Python SDK features: resources, usage, protocols, configuration, development tools, and compatibility."
---
# Features

The DashScope Python SDK is a typed, resource-style client for Alibaba Cloud Model Studio. A `Client` lets resources share an HTTP connection pool. Build requests with keyword arguments and read typed results such as `resp.output_text`.

## Resource map { #resource-map }

| Capability | Client accessor | Guide |
| --- | --- | --- |
| Chat and tool calls | `client.chat` | [Chat and streaming](guides/chat.md) |
| Multimodal understanding | `client.multimodal` | [Multimodal](guides/multimodal.md) |
| Embeddings and rerank | `client.embeddings`, `client.rerank` | [Embeddings and rerank](guides/embeddings-rerank.md) |
| Image and video generation | `client.images`, `client.videos` | [Images and videos](guides/images-videos.md) |
| Speech and meetings | `client.audio`, `client.tingwu` | [Audio](guides/audio.md) |
| Files, models, and fine-tuning | `client.files`, `client.models`, `client.fine_tunes`, `client.deployments` | [Files and fine-tuning](guides/files-finetunes.md) |
| Managed agents and Workflows | `client.agentstudio` | [AgentStudio](guides/agentstudio.md) |
| Token counting | `client.tokenization` | [Tokenization](guides/tokenization.md) |
| Applications and decisions | `client.apps`, `client.decision` | [Client resources](reference/resources.md) |
| Batch and stateful APIs | `client.batches`, `client.batch_chat`, `client.responses`, `client.conversations`, `client.messages` | [Client resources](reference/resources.md) |

Find short calls in [capability recipes](guides/recipes.md), and source code and run commands in the [examples hub](examples.md).

## Sync and async { #sync-async }

- Use `Client` for sync calls. With `AsyncClient`, await requests and consume streams with `async for`. Manage client lifetime with `with` or `async with`, respectively.
- Duplex voice WebSocket sessions use the sync client; choose HTTP TTS or batch transcription for async speech operations.

See [async client](guides/async.md).

## Streaming { #streaming }

Chat streams return incremental output over SSE. Choose `text_stream`, `reasoning_stream`, or `get_final_message()` on `ChatStream` depending on the result you need. The stream is single-pass, and interruption does not trigger automatic resume.

See [chat and streaming](guides/chat.md).

## Protocols and transport { #protocols }

- **Chat:** regular requests use HTTP/JSON and streamed responses use SSE. Choose the `native`, `openai`, or `anthropic` chat protocol with `Client(protocol=...)` or `DASHSCOPE_PROTOCOL`. See [protocol adapters](reference/protocols.md).
- **Duplex audio:** speech and realtime APIs that need bidirectional transport use WebSocket. Choose an [HTTP or WebSocket audio API](guides/audio.md), or follow the separate [Qwen Live guide](guides/qwen-live-python-sdk.md).

## Batch jobs and stateful APIs { #batch }

- `client.batches` is the OpenAI-compatible batch workflow: upload a
  JSONL file, create a discounted bulk job, then poll or `wait` for results.
- `client.batch_chat` keeps the synchronous chat call shape but queues on
  a discounted batch gateway and returns the complete result at once.
- `client.responses` is the stored-response Responses API with SSE
  streaming; `client.conversations` / `client.messages` keep server-side
  conversation history for it.
- `client.fine_tunes.compress` submits model compression (quantization)
  jobs.

See [Client Resources](reference/resources.md).

## Configuration and request options { #configuration }

Configuration resolves from explicit arguments → `dashscope.settings` → environment variables → `~/.dashscope/config.toml` → defaults. The API key can also fall back to a saved key file. Set endpoints, region, workspace, timeouts, and retries on the client. Supported resource methods also accept per-request overrides for credentials, workspace, headers, and retry count.

See [configuration](guides/configuration.md).

## Errors and diagnosis { #errors }

Failed requests raise typed `DashScopeError` subclasses by default. Read the error code, HTTP status, and request ID. HTTP calls retry eligible failures according to policy; streams do not reconnect once iteration has started. Read `error.diagnosis` for local guidance when a rule matches.

See [errors and diagnosis](guides/errors.md).

## Local development { #local-development }

- **Mock debugging:** inject `httpx.MockTransport` for custom test responses, or use the dev mock's `static` and `replay` modes to test HTTP offline. `record` sends real requests and may incur charges. See [local mock debugging](guides/local-mock.md).
- **Tokenization:** use `client.tokenization.count()` for server-side counts or `get_tokenizer()` with an available Qwen vocabulary to estimate budgets locally. First use may download the vocabulary. See [tokenization](guides/tokenization.md).

## SDK-specific capabilities { #sdk-specific }

- **CLI and SDK Expert:** use the [`dashscope` CLI](cli.md) for scripts and machine-readable output. Install `dashscope[expert]` for the optional [SDK Expert](guides/expert.md).
- **Agentic RL:** `client.rl` manages datasets, functions, and jobs. Use `dashscope.applications.finetune.AgenticRL` to submit training jobs and work with custom reward and rollout code. See the [Agentic RL reference](reference/agentic-rl.md).
- **Management plane:** optional `dashscope.management.ManagementClient` (`pip install 'dashscope[management]'`) reads workspaces, API keys, billing and TokenPlan over the RAM OpenAPI, signed with Alibaba Cloud AK/STS credentials instead of the DashScope API key. Read-only for now. See [Management](reference/management.md).
- **Cross-region discovery:** `RegionRouter` answers "which regions serve this model" by probing per-region clients you supply explicitly — discovery only, opt-in via `allow_cross_region=True`, no automatic cross-region fallback. See [Cross-Region Discovery](reference/region-router.md).

## Legacy compatibility { #legacy }

Use 2.x resources for new code. Frozen 1.x public APIs still import from historical paths (for example, `from dashscope import Generation`) and are implemented under `dashscope.legacy_1x`. See [migration](migration.md) and the [legacy API](reference/legacy.md).
