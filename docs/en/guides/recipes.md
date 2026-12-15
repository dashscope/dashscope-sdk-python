---
description: "Copy-paste recipes for every dashscope capability: multimodal, images, videos, embeddings, rerank, decision, tokenization, speech, TingWu, apps, files and models."
---
# Capability recipes

Short runnable snippets, one per capability. Each one is self-contained —
it creates and closes its own client, so any block can be copied and run
on its own. All of them assume an exported `DASHSCOPE_API_KEY` (see
[Quickstart](../quickstart.md)) and use the sync client. `AsyncClient`
mirrors the HTTP calls with `await`; the WebSocket speech synthesis and
file recognition examples below are sync-only. Response fields are typed —
the [API Reference](../reference/client.md) documents each one.

## Dynamic Workflows

AgentStudio manages published JavaScript Workflow definitions. Configure a workspace
with `DASHSCOPE_WORKSPACE`; `DASHSCOPE_AGENTSTUDIO_URL` optionally overrides its endpoint.

```python
from dashscope import Client

with Client() as client:
    studio = client.agentstudio
    workflow = studio.dynamic_workflows.create(
        name="echo-workflow",
        script=(
            "export const meta={name:'echo-workflow'}; "
            "return {value:args.value};"
        ),
        input_schema={"type": "object"},
    )
    try:
        # Omitted script and input_schema stay unchanged.
        studio.dynamic_workflows.update(workflow.id, description="Echo")
        studio.dynamic_workflows.update(
            workflow.id, description=None, input_schema=None,
        )
        latest = studio.dynamic_workflows.retrieve(workflow.id)
        fixed = studio.dynamic_workflows.retrieve_version(workflow.id, 1)
        print("latest:", latest.version, "fixed:", fixed.version)
        for item in studio.dynamic_workflows.list(
            limit=10, include_archived=False,
        ):
            print(item.id, item.version)
        for item in studio.dynamic_workflows.list_versions(workflow.id, limit=10):
            print(item.version)
    finally:
        studio.dynamic_workflows.archive(workflow.id)
```

Creation publishes version 1; updates publish immutable versions. Omitted fields
stay unchanged, `None` clears description/input constraints, and `{}` also clears
input constraints. An empty update leaves the version unchanged. Both list methods
auto-paginate; definition lists support `include_archived`, and list items retain
their script and input schema. Archived definitions and versions remain readable.
`AsyncClient.agentstudio` provides the same operations with `await` and `async for`.

Agent configuration uses independent `multiagent.workflows` and
`multiagent.reuse_workflows` permission switches. Bind existing Workflows by ID and
fixed version; Agent Workflow tools initiate execution. See the [AgentStudio
reference](../reference/agentstudio.md) and the complete
[Dynamic Workflow recipe](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_dynamic_workflows.py),
which binds version 1 to an Agent and archives both dedicated resources in `finally`.

## Multimodal understanding

```python
from dashscope import Client

with Client() as client:
    resp = client.multimodal.chat.create(
        model="qwen-vl-plus",
        messages=[{
            "role": "user",
            "content": [
                {"image": "https://help-static-aliyun-doc.aliyuncs.com/"
                          "file-manage-files/zh-CN/20241022/emyrja/"
                          "dog_and_girl.jpeg"},
                {"text": "What is in this image?"},
            ],
        }],
    )
    print(resp.output_text)
```

The sample image is a public Aliyun docs asset — replace it with your own
publicly reachable URL.

??? example "Full runnable example: multimodal_chat.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/multimodal_vision/multimodal_chat.py"
    ```

## Image generation

Use `generate()` when you only need the result URLs. Some image models return a synchronous `Job` without a task ID to poll. To track the job elsewhere, explicitly call `client.images.jobs.create(...)` and save the `task_id`. See [images and videos](images-videos.md).

```python
from dashscope import Client

with Client() as client:
    job = client.images.generate(
        model="wan2.2-t2i-flash",
        prompt="A cat astronaut floating in space",
    )
    print(job.image_urls)
```

??? example "Full runnable example: images.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/image_video_synthesis/images.py"
    ```

## Video generation

```python
from dashscope import Client

with Client() as client:
    job = client.videos.generate(
        model="wan2.2-t2v-plus",
        prompt="A cat astronaut floating in space",
    )
    print(job.video_url)
```

??? example "Full runnable example: videos.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/image_video_synthesis/videos.py"
    ```

## Text embeddings

```python
from dashscope import Client

with Client() as client:
    resp = client.embeddings.create(
        model="text-embedding-v4",
        input=["hello world", "你好世界"],
    )
    print(len(resp.embeddings[0].embedding))
```

??? example "Full runnable example: embeddings.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/embeddings/embeddings.py"
    ```

## Rerank

```python
from dashscope import Client

with Client() as client:
    resp = client.rerank.create(
        model="gte-rerank-v2",
        query="What is DashScope?",
        documents=["DashScope is a model service.", "The weather is fine."],
        top_n=2,
    )
    print(resp.results)
```

??? example "Full runnable example: rerank.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/rerank/rerank.py"
    ```

## Decision model

`client.decision` calls the System One decision model: it answers typed
questions about a business `state` in one forward pass — multi-choice
(`choice`), yes/no (`noul`) and ordinal scale (`score`) — returning
probability distributions without generating text. See
[Client Resources](../reference/resources.md) for details.

```python
from dashscope import Client
from dashscope.resources.decision import DECISION_MODEL, ChoiceQuestion, NoulQuestion

with Client() as client:
    resp = client.decision.create(
        model=DECISION_MODEL,
        state={"ticket_id": "T-1001", "content": "I was charged twice"},
        questions={
            "department": ChoiceQuestion(
                instructions="Which team should handle this ticket?",
                criteria={
                    "billing": "Billing and refund issues",
                    "technical": "Product faults and usage issues",
                },
            ),
            "escalate": NoulQuestion(
                instructions="Page the on-call engineer?",
            ),
        },
    )
    print(resp.answers["department"].choice)
    print(resp.answers["escalate"].noul)  # P(yes), 0=no 1=yes
```

??? example "Full runnable example: decision.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/decision/decision.py"
    ```

## Token counting

Pass `messages=[...]` instead of `prompt` to count a chat message list.

```python
from dashscope import Client

with Client() as client:
    resp = client.tokenization.count(
        model="qwen3.7-plus",
        prompt="Introduce Hangzhou in one sentence",
    )
    print(resp.input_tokens)
```

??? example "Full runnable example: tokenization.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/tokenization.py"
    ```

## Speech synthesis

!!! note "Sync-only WebSocket API"
    Use `Client` for this example. `AsyncClient.audio.tts` does not expose
    `synthesize()`; adding `await` does not make this call async.

`synthesize()` returns the concatenated audio bytes.

```python
from dashscope import Client

with Client() as client:
    audio = client.audio.tts.synthesize(
        "Hello DashScope",
        model="cosyvoice-v2",
        voice="longxiaochun",
    )
    with open("out.mp3", "wb") as f:
        f.write(audio)
```

??? example "Full runnable example: tts_websocket.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/tts_websocket.py"
    ```

## File recognition

!!! note "Sync-only WebSocket API"
    Use `Client` for this example. `AsyncClient.audio.asr` does not expose
    `recognize_file()`; adding `await` does not make this call async.

```python
from dashscope import Client

with Client() as client:
    for event in client.audio.asr.recognize_file(
        "audio.pcm",
        model="paraformer-realtime-v2",
    ):
        print(event)
```

See [Audio](../reference/audio.md) and the
[Qwen Live guide](qwen-live-python-sdk.md) for realtime sessions.

??? example "Full runnable example: asr_file.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/asr_file.py"
    ```

## TingWu (offline analysis)

`call()` returns the parsed result in one POST. The `fileUrl` and
`appid` below are placeholders — replace them with your own TingWu app
ID and a publicly reachable audio/video URL.

```python
from dashscope import Client

with Client() as client:
    result = client.tingwu.call(
        model="tingwu-automotive-service-inspection",
        input={
            "fileUrl": "https://your-bucket.oss-cn-beijing.aliyuncs.com/meeting.mp3",
            "appid": "your-tingwu-app-id",
        },
    )
    print(result.output)
```

??? example "Full runnable example: tingwu.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/tingwu.py"
    ```

## Application call

```python
from dashscope import Client

with Client() as client:
    resp = client.apps.create(app_id="your-app-id", prompt="Introduce yourself")
    print(resp.text)
```

??? example "Full runnable example: apps.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/applications/apps.py"
    ```

## File upload

```python
from dashscope import Client

with Client() as client:
    file = client.files.upload(file_path="train.jsonl", purpose="fine-tune")
    print(file.file_id)
```

??? example "Full runnable example: files.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/files/files.py"
    ```

## Model list

```python
from dashscope import Client

with Client() as client:
    page = client.models.list()
    print(len(page.items), "models available")
```

??? example "Full runnable example: models.py (auto-synced)"
    ```python
    --8<-- "examples/01_atomic_capabilities/models/models.py"
    ```

The full interface for the remaining capabilities — batch jobs,
fine-tunes, model deployments, agentic RL and multimodal embeddings —
lives in [Client Resources](../reference/resources.md); realtime voice
in the [Qwen Live guide](qwen-live-python-sdk.md), voice & vocabulary
customization in [Audio](../reference/audio.md), and managed agents in
[AgentStudio](../reference/agentstudio.md). Chat completion examples are
in the [Quickstart](../quickstart.md).
