---
description: "Run Python SDK examples offline or against Model Studio, from a first chat request to full application scenarios."
---
# Examples

Start with a working program, then follow the guide for the capability it uses. The examples live in the SDK repository; use the checkout or tag that matches the SDK version you want to try. See the [full repository catalog](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/README.md) for every script and its requirements.

## Run your first example

Clone the [Python SDK repository](https://github.com/dashscope/dashscope-sdk-python). From its root, create a virtual environment and install that checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

=== "Offline: success and errors"

    ```bash
    python examples/02_advanced_engineering/local_mock_debugging.py
    ```

    No API key or cloud request. Look for output text and token usage, then a typed error and an inline error response. See [local mock debugging](guides/local-mock.md).

=== "Cloud: chat and streaming"

    ```bash
    export DASHSCOPE_API_KEY="<your-api-key>"
    python examples/01_atomic_capabilities/text_generation/chat.py
    ```

    Look for a complete reply, then text printed incrementally. Set `DASHSCOPE_MODEL` if needed for your workspace; see [configuration](guides/configuration.md). Cloud calls may incur charges.

## Find an example by capability

| I want to… | Start with | Learn how |
| --- | --- | --- |
| Chat, stream, or make an async request | [Chat script](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/text_generation/chat.py) | [Chat and streaming](guides/chat.md), [async client](guides/async.md) |
| Ask a question about an image | [Multimodal chat](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/multimodal_vision/multimodal_chat.py) | [Multimodal](guides/multimodal.md) |
| Retrieve and rerank knowledge | [Embeddings](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/embeddings/embeddings.py), [rerank](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/rerank/rerank.py) | [Embeddings and rerank](guides/embeddings-rerank.md) |
| Generate images or videos and track tasks | [Images](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/images.py), [videos](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/videos.py) | [Images and videos](guides/images-videos.md) |
| Synthesize, transcribe, or start a live session | [Audio catalog](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/README.md) | [Audio](guides/audio.md), [Qwen Live](guides/qwen-live-python-sdk.md) |
| Upload data or monitor fine-tuning | [Files](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/files/files.py), [fine-tuning](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/fine_tuning/fine_tunes.py) | [Files and fine-tuning](guides/files-finetunes.md) |
| Count tokens or run a managed agent | [Token count](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/text_generation/tokenization.py), [AgentStudio](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio.py) | [Tokenization](guides/tokenization.md), [AgentStudio](guides/agentstudio.md) |
| Run a Sandbox, a Harness Agent or a native Web UI | [Sandbox lifecycle](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox.py), [Sandbox Agent](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_agent.py), [Sandbox Web UI](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_web_ui.py) | [AgentStudio](guides/agentstudio.md) |

Also see the [capability recipes](guides/recipes.md) for applications, decision models, TingWu, and model listing.

## Go from a call to an application

| Layer | What to look for |
| --- | --- |
| `01_atomic_capabilities` | Start here for one capability at a time. Read the request shape, response fields, and each script's prerequisites. |
| `02_advanced_engineering` | Learn [offline mocking](guides/local-mock.md), [client-side caching](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/02_advanced_engineering/client_side_cache.py), and [circuit breaking and failover](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/02_advanced_engineering/circuit_breaker_retry.py). |
| `03_agent_recipes` | Combine calls into a [tool loop](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/tool_call_loop.py), [RAG pipeline](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/rag_expert_system.py), MCP demo, or managed agent. |
| `04_real_world_scenarios` | Read [complete scenarios](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/04_real_world_scenarios/README.md). RAG, meeting transcription, and ticket triage run offline by default; customer service calls the cloud. |
| `05_cli` | Use the [CLI guide](cli.md) and [shell/CI examples](https://github.com/dashscope/dashscope-sdk-python/tree/main/examples/05_cli) for machine-readable output, exit codes, and automation. |

For example, run `python examples/04_real_world_scenarios/production_ready_rag_harness.py` for an offline demo of retrieval, streaming, and failover. Use a test workspace for examples that create cloud resources. The `legacy_1x` directory is archived; use the current layers for new projects and the [migration guide](migration.md) for 1.x code.
