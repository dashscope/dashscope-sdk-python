---
description: "阿里云百炼（DashScope）官方 Python SDK：类型化同步/异步客户端、示例与特性总览。"
---
# DashScope Python SDK

<p class="hero-badges" markdown>
[**v{{ sdk_version }}**](release-notes.md){ .hero-badge }
[**Python 3.9+**](#requirements){ .hero-badge }
[**Apache-2.0**](https://github.com/dashscope/dashscope-sdk-python/blob/main/LICENSE){ .hero-badge }
</p>

`dashscope` SDK 是
[阿里云百炼（Model Studio）](https://help.aliyun.com/zh/model-studio/)
的官方 Python 客户端：对话补全、多模态理解、向量嵌入、重排序、
图像与视频生成、语音合成与识别、实时语音、微调、智能体强化学习、
托管智能体与应用调用。

<div class="hero-cta" markdown>
[快速开始](quickstart.md){ .md-button .md-button--primary }
[浏览示例](examples.md){ .md-button }
[获取 API Key](https://bailian.console.aliyun.com/){ .md-button }
</div>

dashscope SDK 是类型化、资源式客户端——`dashscope.Client()`——沿用 OpenAI SDK
的使用体验：一个客户端持有共享连接池，每种能力以类型化资源挂在
其上，响应是类型化对象，失败默认抛出异常。

迁移既有 1.x 代码？见[从 1.x 迁移](migration.md)。

## 架构：数据面与管控面

SDK 分为两个面，各自拥有独立的客户端、端点与凭证。绝大多数用户只会接触数据面。

| | 数据面（推理） | 管控面（管理） |
|---|---|---|
| 客户端 | `dashscope.Client` / `AsyncClient` | `dashscope.management.ManagementClient` / `AsyncManagementClient` |
| 凭证 | DashScope API Key（`Authorization: Bearer …`） | 阿里云 RAM AccessKey / STS，ACS3-HMAC-SHA256 签名 |
| 端点 | `https://{workspace}.{region}.maas.aliyuncs.com`（或共享网关 `dashscope.aliyuncs.com`） | `https://modelstudio.{region}.aliyuncs.com` |
| 安装 | `pip install dashscope` | `pip install 'dashscope[management]'` |
| 覆盖范围 | 模型调用及 `client.*` 下的全部资源——`chat`、`multimodal`、`embeddings`、`audio`、`images`、`videos`、`files`、`models`、`fine_tunes`（含 `compress`）、`deployments`、`batches`、`batch_chat`、`responses`、`conversations`、`messages`、`apps` | 只读：`workspaces`、`api_keys`、`billing`、`token_plan` |

数据面资源以类型化子资源的形式挂在一个 `Client` 上，同步与异步接口一致。
`client.models.limits` 与 `client.models.permissions` 回答的是「**这把 API Key**
在当前工作空间能用什么」；`Models.is_available(model)` 判断模型是否由当前客户端
所在地域提供。管控面回答的是账号层面的问题——有哪些工作空间、签发了哪些
Key、账单多少——且不承载任何推理流量。

在数据面之上还有两个带独立入口的应用子包——`dashscope.applications.agentstudio`
（托管智能体）与 `dashscope.applications.finetune`（智能体强化学习）；
`RegionRouter` 则只在你显式提供的分地域客户端之间*发现*「哪些地域提供该模型」。

见[客户端与配置](reference/client.md)、[管控面（RAM OpenAPI）](reference/management.md)
与[跨地域发现](reference/region-router.md)。

## 特性

<div class="grid cards" markdown>

-   :material-package-variant:{ .lg .middle } **类型化资源**

    ---

    `client.chat`、`client.images`、`client.audio`……每种能力都以
    类型化资源挂在同一个客户端上。

-   :material-sync:{ .lg .middle } **同步与异步**

    ---

    支持异步的 HTTP 接口可通过 `AsyncClient` 用 `await` 调用；双工 WebSocket 语音会话仅支持同步。

-   :material-api:{ .lg .middle } **三种对话协议**

    ---

    对话补全可选择 `native`、`openai` 或 `anthropic` 协议适配器。

-   :material-database-outline:{ .lg .middle } **批量与有状态 API**

    ---

    文件输入的 `batches`、排队执行的 `batch_chat`、可存储的 `responses`
    与服务端历史 `conversations`，以及原生内容块的 `messages`。

-   :material-earth:{ .lg .middle } **管控面与跨地域发现**

    ---

    只读的 `ManagementClient`（工作空间 / API Key / 账单 / TokenPlan，RAM 凭证）
    与用于显式跨地域模型发现的 `RegionRouter`。

-   :material-waveform:{ .lg .middle } **像读文本一样的流式**

    ---

    像遍历普通文本一样迭代 `.text_stream` / `.reasoning_stream`。

-   :material-stethoscope:{ .lg .middle } **类型化错误与自诊断**

    ---

    异常携带 `code` 与 `request_id`；可选本地自诊断，另有离线
    dev mock。

-   :material-console:{ .lg .middle } **真正的命令行**

    ---

    在 shell 里脚本化所有资源；裸跑 `dashscope` 则打开
    [SDK Expert](guides/expert.md) AI 助手（AgenticX）。

</div>

完整列表见[特性](features.md)。

## 要求 { #requirements }

- Python 3.9+（可选交互式助手需要 3.10+）。
- 百炼 API Key——在[百炼控制台](https://bailian.console.aliyun.com/)
  创建后导出：

```shell
export DASHSCOPE_API_KEY="sk-..."
```

## 安装

```shell
pip install -U dashscope
```

基础安装覆盖 SDK API 调用、`dashscope` CLI、Agentic RL 任务提交与
reward/rollout 编写、本地分词器。RL 函数服务器与 OpenTelemetry 链路
追踪需 `pip install "dashscope[agentic-rl]"`。可选 extras 还用于配置
交互式 AI 助手，例如 `pip install "dashscope[expert]"`（见
[SDK 专家（AgenticX）](guides/expert.md)）。

## 示例

### 创建它

```python
import dashscope

client = dashscope.Client()  # 读取 DASHSCOPE_API_KEY
```

### 运行它

=== "同步"

    ```python
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": "讲个笑话"}],
    )
    print(resp.output_text)
    print(resp.usage.total_tokens)
    ```

    或一行式：`dashscope.chat("qwen-plus", "讲个笑话")`。

=== "异步"

    ```python
    import asyncio
    import dashscope

    async def main():
        async with dashscope.AsyncClient() as client:
            resp = await client.chat.completions.create(
                model="qwen-plus",
                messages=[{"role": "user", "content": "你好！"}],
            )
            print(resp.output_text)

    asyncio.run(main())
    ```

### 流式运行它

传入 `stream=True` 得到 `ChatStream`。流是一次性的，两种消费方式
二选一——不能先遍历增量、再调用 `get_final_message()` 聚合：

=== "消费增量"

    ```python
    stream = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": "写一首关于海的俳句"}],
        stream=True,
    )
    for text in stream.text_stream:
        print(text, end="", flush=True)
    ```

=== "直接聚合"

    ```python
    stream = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": "写一首关于海的俳句"}],
        stream=True,
    )
    final = stream.get_final_message()  # 消费整个流并组装为类型化响应
    print(final.output_text)
    ```

流耗尽时自动关闭连接；中途放弃可调用 `stream.close()` 提前释放。

### 和它对话（实时语音）

`client.audio.live` 通过 WebSocket 运行全双工语音会话——完整接入
流程见 [Qwen Live 指南](guides/qwen-live-python-sdk.md)。

## 命令行（CLI）

安装 SDK 的同时会安装 `dashscope` 命令。CLI 覆盖主要 SDK 资源，
多数能力可以直接在 shell 里脚本化：

```bash
dashscope version                 # 打印 SDK 版本
dashscope auth login              # 保存 API Key
dashscope chat create --model qwen-plus --prompt "你好！"
dashscope -o json ft list         # 机器可读输出，便于脚本处理
```

覆盖对话、多模态、向量嵌入、图像/视频、音频、文件、微调、智能体
强化学习等能力，并提供协议、区域与输出格式等全局选项。不带任何
参数运行 `dashscope` 会启动可选的交互式 AI 助手
（`pip install "dashscope[expert]"`）。**冻结的 1.x 命令树仍以
`dashscope1` 提供。**详见[命令行工具](cli.md)。

## AI 助手（SDK Expert）

不带参数运行 `dashscope`（或 `dashscope expert`）会启动
**DashScope SDK Expert**——由 AgenticX 驱动的智能体助手，直接在
终端里解答 SDK 问题、生成可运行示例、诊断错误。需要 Python 3.10+
与可选 extra：

```bash
pip install -U "dashscope[expert]"
dashscope                                     # 交互式助手
dashscope expert "如何流式输出对话结果？"       # 一次性提问后退出
```

启动方式、首次运行的 Expert 配置与故障排查见
[SDK 专家（AgenticX）](guides/expert.md)。

## 协议与传输 { #protocols }

`client.chat.completions` 可通过 `protocol=` 选择三种对话协议适配器。非流式对话走 HTTP/JSON，流式对话通过 SSE 返回：

```python
client = dashscope.Client(protocol="openai")  # 或 "native"、"anthropic"
```

双工实时语音走 WebSocket，由对应的语音接口选择，不受对话的 `protocol=` 设置影响。见[协议与传输](reference/protocols.md)和[语音指南](guides/audio.md)。

## 错误与诊断

失败抛出类型化 `DashScopeError` 子类，携带 `code`、`request_id` 与
响应体；可选的本地诊断在 `error.diagnosis` 上附加结构化修复建议。
见[错误（Errors）](reference/errors.md)与[开发工具](reference/devkit.md)。

## 旧版 1.x

完整 1.x 接口仍可从历史导入路径使用
（`from dashscope import Generation`），由冻结门面实现。
见[旧版 1.x](reference/legacy.md)。

## 依赖关系

基础安装引入 `requests`、`aiohttp`、`httpx` + `httpx-sse`、
`websocket-client`、`pydantic`（v2）、`tenacity`、`tiktoken`，以及
CLI 所需的 `typer` + `rich`。可选助手 extras 见上文「安装」一节。

## 许可证

本项目采用
[Apache License 2.0](https://github.com/dashscope/dashscope-sdk-python/blob/main/LICENSE)
授权。
