---
description: "客户端资源命名空间 API 参考：向量嵌入、图像、视频、文件、微调等。"
---
# 客户端资源（Resources）

挂载在 `Client` 与 `AsyncClient` 上的资源命名空间。
各节列出同步与异步类及其响应模型。

## 向量嵌入（Embeddings）

`client.embeddings` —— 文本向量调用与批量任务。

::: dashscope.resources.embeddings.Embeddings

::: dashscope.resources.embeddings.AsyncEmbeddings

::: dashscope.resources.embeddings.EmbeddingJobs

::: dashscope.resources.embeddings.AsyncEmbeddingJobs

::: dashscope.resources.embeddings.Embedding

::: dashscope.resources.embeddings.EmbeddingResponse

::: dashscope.resources.embeddings.OpenAIEmbedding

::: dashscope.resources.embeddings.OpenAIEmbeddingResponse

## 多模态（Multimodal）

`client.multimodal` —— 多模态对话与向量嵌入。原生多模态 API 直接使用 `client.multimodal.chat.create(...)`；与 `client.chat.completions` 不同，这里没有 `completions` 层。`AsyncClient` 命名相同。

::: dashscope.resources.multimodal.Multimodal

::: dashscope.resources.multimodal.AsyncMultimodal

::: dashscope.resources.multimodal.chat.MultimodalChat

::: dashscope.resources.multimodal.chat.AsyncMultimodalChat

::: dashscope.resources.multimodal.embeddings.MultimodalEmbeddings

::: dashscope.resources.multimodal.embeddings.AsyncMultimodalEmbeddings

::: dashscope.resources.multimodal.embeddings.EmbeddingItem

## 重排序（Rerank）

`client.rerank` —— 文档重排序。

::: dashscope.resources.rerank.Rerank

::: dashscope.resources.rerank.AsyncRerank

::: dashscope.resources.rerank.RerankResponse

::: dashscope.resources.rerank.RerankResult

::: dashscope.resources.rerank.RerankDocument

## 图像（Images）

`client.images` —— 图像生成任务。

::: dashscope.resources.images.Images

::: dashscope.resources.images.AsyncImages

::: dashscope.resources.images.ImageJobs

::: dashscope.resources.images.AsyncImageJobs

::: dashscope.resources.images.OpenAIImage

::: dashscope.resources.images.OpenAIImageResponse

## 视频（Videos）

`client.videos` —— 视频生成任务。

::: dashscope.resources.videos.Videos

::: dashscope.resources.videos.AsyncVideos

::: dashscope.resources.videos.VideoJobs

::: dashscope.resources.videos.AsyncVideoJobs

::: dashscope.resources.videos.FaceDetection

## 文件（Files）

`client.files` —— 文件上传、列表与删除。

::: dashscope.resources.files.Files

::: dashscope.resources.files.AsyncFiles

::: dashscope.resources.files.File

::: dashscope.resources.files.FileList

::: dashscope.resources.files.DeletionStatus

## 临时媒体上传

`client.uploads.upload(file=..., model=...)` 返回供模型输入使用的 `oss://` URL，不返回 API Key、下载链接或模型文件 ID。

::: dashscope.resources.uploads.Uploads

::: dashscope.resources.uploads.AsyncUploads

## 模型（Models）

`client.models` —— 模型目录。

`client.models.limits` 与 `client.models.permissions` 是限定在当前 API Key 所在工作
空间的**数据面**查询：`limits.get(model)` 返回模型配额，
`permissions.get(model, authorization_scope="AUTHORIZED")` 返回已授权标记
（默认 AUTHORIZABLE 列出的是*可*授权的模型），`Models.is_available(model)`
只查当前客户端所在地域的目录。它们与其他资源一样使用 DashScope API Key 鉴权。
账号层面的问题——有哪些工作空间、签发了哪些 Key——属于管控面
（`dashscope.management.ManagementClient`，RAM 凭证）；见
[管控面（RAM OpenAPI）](management.md)。

??? example "完整可运行示例：model_limits.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/models/model_limits.py"
    ```

::: dashscope.resources.models.Models

::: dashscope.resources.models.AsyncModels

::: dashscope.resources.models.Model

::: dashscope.resources.models.ModelList

::: dashscope.resources.models.ModelPrice

::: dashscope.resources.models.ModelPriceRange

::: dashscope.resources.models.InferenceMetadata

::: dashscope.resources.models.ModelInfo

::: dashscope.resources.models.RateLimit

::: dashscope.resources.models.ModelQuota

::: dashscope.resources.models.QuotaList

::: dashscope.resources.models.PermissionDetail

::: dashscope.resources.models.ModelPermission

::: dashscope.resources.models.PermissionList

::: dashscope.resources.models.ModelLimits

::: dashscope.resources.models.AsyncModelLimits

::: dashscope.resources.models.ModelPermissions

::: dashscope.resources.models.AsyncModelPermissions

## 微调（Fine-tunes）

`client.fine_tunes` —— 微调任务、日志与事件。

::: dashscope.resources.fine_tunes.FineTunes

::: dashscope.resources.fine_tunes.AsyncFineTunes

::: dashscope.resources.fine_tunes.FineTune

::: dashscope.resources.fine_tunes.FineTuneList

::: dashscope.resources.fine_tunes.JobLogs

::: dashscope.resources.fine_tunes.FineTuneEvent

## 部署（Deployments）

`client.deployments` —— 模型部署。

!!! note "PTU 已延后"
    传入 `plan="ptu"`、`ptu_capacity` 或 `pre_paid_info`（直接传或通过
    `extra_body`）会抛出 `ValueError`：本版本不提供 PTU 吞吐预留。

::: dashscope.resources.deployments.Deployments

::: dashscope.resources.deployments.AsyncDeployments

::: dashscope.resources.deployments.Deployment

::: dashscope.resources.deployments.DeploymentList

::: dashscope.resources.deployments.DeploymentEvent

## 应用（Apps）

`client.apps` —— 应用补全（智能体 / 工作流）。

::: dashscope.resources.apps.Apps

::: dashscope.resources.apps.AsyncApps

::: dashscope.resources.apps.AppCompletions

::: dashscope.resources.apps.AsyncAppCompletions

::: dashscope.resources.apps.AppCompletion

::: dashscope.resources.apps.AppStream

::: dashscope.resources.apps.AsyncAppStream

::: dashscope.resources.apps.AppUsage

::: dashscope.resources.apps.Thought

::: dashscope.resources.apps.DocReference

::: dashscope.resources.apps.WorkflowMessage

::: dashscope.resources.apps.AppModelUsage

## 听悟（TingWu）

`client.tingwu` —— 会议转写与分析。

离线请求可用 `client.tingwu.create(...)`，它是 `client.tingwu.call(...)` 的别名；`AsyncClient` 同样支持。实时入口不变。

::: dashscope.resources.tingwu.TingWu

::: dashscope.resources.tingwu.AsyncTingWu

::: dashscope.resources.tingwu.TingWuRealtime

::: dashscope.resources.tingwu.TingWuResult

## 决策（Decision）

`client.decision` —— 结构化决策 / 评判调用。

::: dashscope.resources.decision.Decision

::: dashscope.resources.decision.AsyncDecision

::: dashscope.resources.decision.DecisionResponse

::: dashscope.resources.decision.DecisionAnswer

::: dashscope.resources.decision.ChoiceQuestion

::: dashscope.resources.decision.NoulQuestion

::: dashscope.resources.decision.ScoreQuestion

## 分词（Tokenization）

`client.tokenization` —— Token 计数。

::: dashscope.resources.tokenization.Tokenization

::: dashscope.resources.tokenization.AsyncTokenization

::: dashscope.resources.tokenization.TokenCount

## 强化学习（Reinforcement learning）

`client.rl` —— 智能体 RL 数据集、函数与任务。

::: dashscope.resources.reinforcement_learning.Rl

::: dashscope.resources.reinforcement_learning.AsyncRl

::: dashscope.resources.reinforcement_learning.RlJobs

::: dashscope.resources.reinforcement_learning.AsyncRlJobs

::: dashscope.resources.reinforcement_learning.RegisteredFunctions

::: dashscope.resources.reinforcement_learning.UploadedData

## 共享异步任务模型

长耗时服务（图像、视频、转写、批量向量）共享同一套任务契约：
`jobs.create(...)` 提交并返回 `PENDING`/`RUNNING` 的 `Job`；
`jobs.fetch(task_id)` 读取一次快照；`jobs.wait(job)` 以指数退避轮询，
直到终态（`SUCCEEDED` / `FAILED` / `CANCELED` / `UNKNOWN`）或等待
`timeout`（默认 24 小时）到期；`jobs.cancel(task_id)` 取消 `PENDING`
任务。一步式 `generate()` 则提交并等待完成。

`FAILED` 任务默认抛出异常；`Client(raise_on_error=False)` 时以 `Job`
信封返回——检查 `job.status` / `job.is_error`。`UNKNOWN` 也是终态：
网关对不存在的任务 ID 报告该状态，因此请检查 `job.succeeded`，
不要依赖 `wait()` 抛异常来区分。`strict_validation`、`raise_on_error`
与 `raw=True` 的关系见
[类型——原始响应与解析](types.md#raw-responses-parsing)。

`client.jobs.fetch/list/wait` 可查询原生 `/tasks` 任务，无需知道最初的模型资源。普通提交、取消仍使用原资源的 `.jobs`；兼容 Batch、模型调优和压缩任务不走此入口。

::: dashscope.resources._jobs.Job

::: dashscope.resources._jobs.JobResult

::: dashscope.resources._jobs.JobList

::: dashscope.resources._jobs.Jobs

::: dashscope.resources._jobs.AsyncJobs

::: dashscope.resources._jobs.TaskQueries

::: dashscope.resources._jobs.AsyncTaskQueries

## Batch Chat

??? example "完整可运行示例：batch_chat.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/batch/batch_chat.py"
    ```

::: dashscope.resources.batch_chat.BatchChatCompletions

::: dashscope.resources.batch_chat.AsyncBatchChatCompletions

::: dashscope.resources.batch_chat.BatchChat

::: dashscope.resources.batch_chat.AsyncBatchChat

## Batches

??? example "完整可运行示例：batch_jobs.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/batch/batch_jobs.py"
    ```

::: dashscope.resources.batches.BatchFile

::: dashscope.resources.batches.RequestCounts

::: dashscope.resources.batches.BatchErrorItem

::: dashscope.resources.batches.BatchErrors

::: dashscope.resources.batches.Batch

::: dashscope.resources.batches.BatchFileList

::: dashscope.resources.batches.BatchList

::: dashscope.resources.batches.FileDeletion

::: dashscope.resources.batches.FileContent

::: dashscope.resources.batches.BatchFiles

::: dashscope.resources.batches.AsyncBatchFiles

::: dashscope.resources.batches.Batches

::: dashscope.resources.batches.AsyncBatches

## Conversations

??? example "完整可运行示例：conversations.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/responses/conversations.py"
    ```

::: dashscope.resources.conversations.ConversationItemList

::: dashscope.resources.conversations.ConversationItems

::: dashscope.resources.conversations.AsyncConversationItems

::: dashscope.resources.conversations.Conversations

::: dashscope.resources.conversations.AsyncConversations

## Fine Tunes Compress

??? example "完整可运行示例：compress.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/fine_tuning/compress.py"
    ```

::: dashscope.resources.fine_tunes_compress.CompressError

::: dashscope.resources.fine_tunes_compress.CompressJob

::: dashscope.resources.fine_tunes_compress.CompressJobList

::: dashscope.resources.fine_tunes_compress.CompressHyperParameter

::: dashscope.resources.fine_tunes_compress.CompressTemplate

::: dashscope.resources.fine_tunes_compress.CompressCustomModel

::: dashscope.resources.fine_tunes_compress.CompressTemplateList

::: dashscope.resources.fine_tunes_compress.CompressTemplates

::: dashscope.resources.fine_tunes_compress.CompressJobs

::: dashscope.resources.fine_tunes_compress.Compress

::: dashscope.resources.fine_tunes_compress.AsyncCompressTemplates

::: dashscope.resources.fine_tunes_compress.AsyncCompressJobs

::: dashscope.resources.fine_tunes_compress.AsyncCompress

## Messages

??? example "完整可运行示例：anthropic_messages.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/messages/anthropic_messages.py"
    ```

::: dashscope.resources.messages.MessageStream

::: dashscope.resources.messages.AsyncMessageStream

::: dashscope.resources.messages.Messages

::: dashscope.resources.messages.AsyncMessages

## Responses

??? example "完整可运行示例：responses.py（自动同步）"
    ```python
    --8<-- "examples/01_atomic_capabilities/responses/responses.py"
    ```

::: dashscope.resources.responses.InputItemList

::: dashscope.resources.responses.ResponseStream

::: dashscope.resources.responses.AsyncResponseStream

::: dashscope.resources.responses.InputItems

::: dashscope.resources.responses.AsyncInputItems

::: dashscope.resources.responses.Responses

::: dashscope.resources.responses.AsyncResponses
