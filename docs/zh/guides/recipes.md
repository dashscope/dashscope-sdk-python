---
description: "dashscope 各能力的即抄即用示例：多模态、图像、视频、向量、重排序、决策、Token 计数、语音、听悟、应用、文件与模型。"
---
# 能力速查示例

每个能力一段可直接运行的短示例，均自包含客户端的创建与释放，
可单独复制运行。均假设已导出 `DASHSCOPE_API_KEY`
（见[快速开始](../quickstart.md)），并使用同步客户端。`AsyncClient`
以 `await` 镜像 HTTP 调用；下方基于 WebSocket 的语音合成与文件识别
示例仅支持同步客户端。响应字段均为类型化对象，
[API 参考](../reference/client.md)逐一说明。

## Dynamic Workflow

AgentStudio 管理已发布的 JavaScript Workflow 定义。通过 `DASHSCOPE_WORKSPACE`
指定工作空间，可用 `DASHSCOPE_AGENTSTUDIO_URL` 覆盖其接口地址。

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
        # 省略的 script 和 input_schema 保持原值。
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

创建即发布版本 1，更新产生新的不可变版本。更新时省略字段表示保留原值，
`None` 可清空描述或输入约束，`{}` 也可清空输入约束，空更新不增加版本。
两种列表均支持自动翻页，定义列表支持 `include_archived`，列表项包含完整脚本
和输入约束。归档后仍可读取详情和固定版本。`AsyncClient.agentstudio` 提供对应
异步操作，使用 `await` 和 `async for`。

Agent 配置中的 `multiagent.workflows` 和 `multiagent.reuse_workflows` 是独立权限开关。
既有 Workflow 通过 ID 和固定版本绑定，实际执行由 Agent 的 Workflow 工具发起。
参见 [AgentStudio API 参考](../reference/agentstudio.md) 和完整的
[Dynamic Workflow 示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_dynamic_workflows.py)：
示例将版本 1 绑定到 Agent，并在 `finally` 中归档两个专用资源。

## 多模态理解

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
                {"text": "这张图里有什么？"},
            ],
        }],
    )
    print(resp.output_text)
```

示例图片来自阿里云公开文档素材；替换为你自己的可公网访问 URL 即可。

??? example "完整可运行示例：multimodal_chat.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/multimodal_vision/multimodal_chat.py"
    ```

## 图像生成

只需要结果 URL 时用 `generate()`。部分图像模型同步返回 `Job`，没有可轮询的任务 ID。要在别处跟踪任务，显式用 `client.images.jobs.create(...)` 并保存 `task_id`。见[图像与视频](images-videos.md)。

```python
from dashscope import Client

with Client() as client:
    job = client.images.generate(
        model="wan2.2-t2i-flash",
        prompt="一只漂浮在太空中的猫宇航员",
    )
    print(job.image_urls)
```

??? example "完整可运行示例：images.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/image_video_synthesis/images.py"
    ```

## 视频生成

```python
from dashscope import Client

with Client() as client:
    job = client.videos.generate(
        model="wan2.2-t2v-plus",
        prompt="一只漂浮在太空中的猫宇航员",
    )
    print(job.video_url)
```

??? example "完整可运行示例：videos.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/image_video_synthesis/videos.py"
    ```

## 文本向量

```python
from dashscope import Client

with Client() as client:
    resp = client.embeddings.create(
        model="text-embedding-v4",
        input=["hello world", "你好世界"],
    )
    print(len(resp.embeddings[0].embedding))
```

??? example "完整可运行示例：embeddings.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/embeddings/embeddings.py"
    ```

## 重排序

```python
from dashscope import Client

with Client() as client:
    resp = client.rerank.create(
        model="gte-rerank-v2",
        query="什么是 DashScope？",
        documents=["DashScope 是模型服务。", "今天天气不错。"],
        top_n=2,
    )
    print(resp.results)
```

??? example "完整可运行示例：rerank.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/rerank/rerank.py"
    ```

## 决策模型

`client.decision` 调用 System One 决策模型：对业务 `state` 一次性回答
多选（choice）、是否（noul）、等级打分（score）问题，返回概率分布，
不生成文本。详见[客户端资源](../reference/resources.md)。

```python
from dashscope import Client
from dashscope.resources.decision import DECISION_MODEL, ChoiceQuestion, NoulQuestion

with Client() as client:
    resp = client.decision.create(
        model=DECISION_MODEL,
        state={"ticket_id": "T-1001", "content": "我的账单被重复扣款了"},
        questions={
            "department": ChoiceQuestion(
                instructions="这个工单应该由哪个团队处理？",
                criteria={
                    "billing": "账单与退款问题",
                    "technical": "产品故障与使用问题",
                },
            ),
            "escalate": NoulQuestion(
                instructions="是否需要升级给值班工程师？",
            ),
        },
    )
    print(resp.answers["department"].choice)
    print(resp.answers["escalate"].noul)  # P(是)，0=否 1=是
```

??? example "完整可运行示例：decision.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/decision/decision.py"
    ```

## Token 计数

也可传 `messages=[...]` 统计对话消息列表的 token。

```python
from dashscope import Client

with Client() as client:
    resp = client.tokenization.count(
        model="qwen3.7-plus",
        prompt="请用一句话介绍杭州",
    )
    print(resp.input_tokens)
```

??? example "完整可运行示例：tokenization.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/tokenization.py"
    ```

## 语音合成

!!! note "仅支持同步的 WebSocket API"
    此示例需使用 `Client`。`AsyncClient.audio.tts` 不提供
    `synthesize()`，不能仅通过添加 `await` 改为异步调用。

`synthesize()` 返回拼接后的音频字节。

```python
from dashscope import Client

with Client() as client:
    audio = client.audio.tts.synthesize(
        "你好，DashScope",
        model="cosyvoice-v2",
        voice="longxiaochun",
    )
    with open("out.mp3", "wb") as f:
        f.write(audio)
```

??? example "完整可运行示例：tts_websocket.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/tts_websocket.py"
    ```

## 文件识别

!!! note "仅支持同步的 WebSocket API"
    此示例需使用 `Client`。`AsyncClient.audio.asr` 不提供
    `recognize_file()`，不能仅通过添加 `await` 改为异步调用。

```python
from dashscope import Client

with Client() as client:
    for event in client.audio.asr.recognize_file(
        "audio.pcm",
        model="paraformer-realtime-v2",
    ):
        print(event)
```

实时会话见[语音](../reference/audio.md)与
[Qwen Live 指南](qwen-live-python-sdk.md)。

??? example "完整可运行示例：asr_file.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/asr_file.py"
    ```

## 听悟（离线分析）

`call()` 一次 POST 返回解析后的结果。下方 `fileUrl` 与 `appid` 为
占位符，需替换为你自己的听悟应用 ID 和可公网访问的音视频地址。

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

??? example "完整可运行示例：tingwu.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/tingwu.py"
    ```

## 应用调用

```python
from dashscope import Client

with Client() as client:
    resp = client.apps.create(app_id="your-app-id", prompt="介绍一下你自己")
    print(resp.text)
```

??? example "完整可运行示例：apps.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/applications/apps.py"
    ```

## 文件上传

```python
from dashscope import Client

with Client() as client:
    file = client.files.upload(file_path="train.jsonl", purpose="fine-tune")
    print(file.file_id)
```

??? example "完整可运行示例：files.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/files/files.py"
    ```

## 模型列表

```python
from dashscope import Client

with Client() as client:
    page = client.models.list()
    print(len(page.items), "个可用模型")
```

??? example "完整可运行示例：models.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/models/models.py"
    ```

其余能力的完整接口——批量任务、微调、模型部署、智能体强化学习、
多模态向量——见[客户端资源](../reference/resources.md)；实时语音见
[Qwen Live 指南](qwen-live-python-sdk.md)，声音与热词定制见
[语音](../reference/audio.md)，托管智能体见
[AgentStudio](../reference/agentstudio.md)。对话补全示例见
[快速开始](../quickstart.md)。
