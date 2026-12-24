# DashScope Python SDK

> [English](README.md) | **中文**

**文档站点**：[dashscope.github.io/dashscope-sdk-python](https://dashscope.github.io/dashscope-sdk-python/zh/) —— [English docs](https://dashscope.github.io/dashscope-sdk-python/)

DashScope Python SDK 是[阿里云百炼（Model Studio）](https://help.aliyun.com/zh/model-studio/)的官方客户端，覆盖文本生成、多模态理解、向量（Embedding）、重排（Rerank）、图像/视频生成、语音合成与识别、模型调优、Agentic RL、应用调用等能力。

**2.0 版本**引入了资源风格的客户端 —— `dashscope.Client()`，其易用性对标 OpenAI SDK：一个客户端持有共享连接池，每项能力都以类型化资源的形式挂载其上（`client.chat`、`client.images`、`client.audio`……），响应是类型化对象而非裸字典，失败默认抛出异常。1.x 的完整公开接口仍保留在历史导入路径上，由 `dashscope.legacy_1x` 下的 Facade 实现；AgentStudio 与 Agentic RL 与 2.0 共享同一套业务核心，但各自的公开返回类型与错误契约保持独立。

## 2.0 新特性

| | 1.x | 2.0 |
|---|---|---|
| 入口 | 模块级静态类：`Generation.call(...)` | 资源风格客户端：`client.chat.completions.create(...)` |
| 一行调用 | —— | `dashscope.chat("qwen-plus", "讲个笑话")` |
| 响应 | 裸字典；需判断 `status_code == HTTPStatus.OK` | 类型化对象；直接读 `resp.output_text`、`resp.usage.total_tokens` |
| 错误 | 手动检查 `resp.code` / `resp.message` | 默认抛出类型化的 `DashScopeError` 异常 *（完善中）* |
| 流式 | 裸帧生成器 | `ChatStream`，提供 `.text_stream`、`.reasoning_stream`、`.get_final_message()` |
| 协议 | DashScope 原生 + 单独的 compatible-mode 入口 | 一个客户端通过 `protocol=` 讲 `native`、`openai` 或 `anthropic` |
| 异步 | 独立的 `Aio*` 类 | `dashscope.AsyncClient()` 镜像同步接口（双工语音 WebSocket 会话除外） |
| 连接 | 每次调用新建 session | 每个客户端一个 keep-alive 连接池，跨资源共享 |
| 配置 | 模块级全局变量（`dashscope.api_key`、`set_region`） | 分层：参数 → `dashscope.settings` → 环境变量 → `~/.dashscope/config.toml` |

## 安装

```shell
pip install -U dashscope
```

基础安装包含 SDK API 调用、`dashscope` CLI 命令、Agentic RL 任务提交与 reward/rollout 编写、本地 tokenizer，要求 Python 3.9+。可选功能组用于配置由 `dashscope-agenticx` 提供的 AI 助手；助手要求 Python 3.10+：

| Extra | 提供的能力 | 安装命令 |
|-------|----------|---------|
| `agentic-rl` | Agentic RL reward/rollout 函数服务器与 OpenTelemetry 链路追踪 | `pip install "dashscope[agentic-rl]"` |
| `expert` | 交互式 AI 助手（DashScope SDK Expert） | `pip install "dashscope[expert]"` |
| `expert-openai` | 让助手使用 OpenAI 兼容的模型服务方 | `pip install "dashscope[expert-openai]"` |
| `expert-anthropic` | 让助手使用 Anthropic 模型服务方 | `pip install "dashscope[expert-anthropic]"` |
| `expert-voice` | 助手的语音输入与语音播报 | `pip install "dashscope[expert-voice]"` |
| `expert-camera` | 助手的摄像头采集图片输入 | `pip install "dashscope[expert-camera]"` |
| `expert-all` | 以上全部（含 `expert`） | `pip install "dashscope[expert-all]"` |

原有的 `acli*` extra 名作为向后兼容别名保留，依赖完全相同。

从源码安装：

```shell
pip install -e .
```

## 快速开始

先配置 API Key（[如何获取](https://help.aliyun.com/zh/model-studio/get-api-key)）：

```shell
export DASHSCOPE_API_KEY="sk-xxx"
```

**一行调用** —— 最快拿到一次补全：

```python
import dashscope

completion = dashscope.chat("qwen-plus", "讲个笑话")
print(completion.output_text)
```

**客户端** —— 正式项目的推荐写法。一个客户端，跨调用复用：

```python
import dashscope

client = dashscope.Client()  # 读取 DASHSCOPE_API_KEY

resp = client.chat.completions.create(
    model="qwen-plus",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "你是谁？"},
    ],
)
print(resp.output_text)
print(resp.usage.total_tokens, "tokens |", resp.request_id)
```

**流式** —— `stream=True` 返回 `ChatStream`：

```python
stream = client.chat.completions.create(
    model="qwen-plus",
    messages=[{"role": "user", "content": "写一首关于大海的俳句"}],
    stream=True,
)
for text in stream.text_stream:
    print(text, end="", flush=True)

# 或者把整个流合并成一个 ChatCompletion（含 usage）：
# final = stream.get_final_message()
```

**异步** —— `AsyncClient` 镜像同步接口：

```python
import asyncio
import dashscope

async def main():
    client = dashscope.AsyncClient()
    resp = await client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": "你好"}],
    )
    print(resp.output_text)
    await client.aclose()

asyncio.run(main())
```

## 核心概念

### 客户端

`dashscope.Client()`（以及 `dashscope.AsyncClient()`）是唯一入口。它持有一个被所有资源调用共享的 keep-alive 连接池，并以属性形式暴露各项能力：

```python
client = dashscope.Client(
    api_key="sk-xxx",       # 默认取 DASHSCOPE_API_KEY
    workspace="ws-xxx123",  # 默认取 DASHSCOPE_WORKSPACE
    region="cn-beijing",    # 默认取 DASHSCOPE_REGION
    protocol="native",      # native | openai | anthropic
    timeout=300.0,
    max_retries=2,
    base_url=None,          # 整体覆盖端点；默认取 DASHSCOPE_BASE_URL
    config_path=None,       # 指定其他 config.toml；默认取 DASHSCOPE_CONFIG
    protocol_options=None,  # 透传给所选协议适配器的额外关键字参数
    raise_on_error=True,    # False 时返回错误响应对象而不抛异常
    http_client=None,       # 自备 httpx.Client（AsyncClient 用 httpx.AsyncClient）
)
```

所有选项均为关键字参数（keyword-only）。

用上下文管理器可自动关闭连接池；也可用 `with_options()` 派生一个变体（未指定的选项会被继承；当连接级选项不变时共享同一连接池）：

```python
with dashscope.Client() as client:
    client.chat.completions.create(model="qwen-plus", messages=["hi"])

low_latency = client.with_options(timeout=10.0, max_retries=0)
```

每次调用还接受请求级的 `api_key=`、`workspace=`、`timeout=` 覆盖。

需要代理、自定义连接数上限或 event hook？传入自己的 `http_client=httpx.Client(...)`（`AsyncClient` 对应 `httpx.AsyncClient`）。SDK 仍会在其之上完成鉴权、重试和绝对端点 URL 拼接，并且不会关闭不属于它的客户端。

### 协议

一个客户端可以讲三种线路协议，通过 `protocol=`（或 `DASHSCOPE_PROTOCOL` / `settings.protocol`）选择。无论哪种协议，请求/响应对象都保持同一套规范化的类型形态 —— 变化的只是线路格式：

| `protocol` | 请求的目标 | 适用场景 |
|------------|----------|----------|
| `native`（默认） | DashScope 原生 API（`/api/v1`） | 需要 DashScope 的完整能力 |
| `openai` | OpenAI 兼容模式（`/compatible-mode/v1`） | 迁移 OpenAI 代码 —— 无需 `openai` 库 |
| `anthropic` | Anthropic 兼容模式（`/apps/anthropic`） | 迁移 Anthropic Messages 代码 |

```python
client = dashscope.Client(protocol="openai")
resp = client.chat.completions.create(
    model="qwen-plus",
    messages=[{"role": "user", "content": "你好"}],
)
```

### 类型化响应

每个响应都是类型化对象。对于对话，用 `output_text` 读取第一个 choice，或深入 `choices`、`usage`、`search_info`、`request_id`、`model`：

```python
resp = client.chat.completions.create(model="qwen-plus", messages=["hi"])

resp.output_text                       # choices[0].message.content
resp.choices[0].message.content        # 等价，显式写法
resp.choices[0].message.reasoning_content  # 思考模型的推理内容（若有）
resp.choices[0].message.tool_calls     # 工具调用（若有）
resp.usage.input_tokens                # 还有 .output_tokens / .total_tokens
resp.request_id
```

所有响应共享统一信封：`request_id`、`status_code`、`code`、`message`、`is_error`，以及原始的 `headers`。

### 分页

列表类接口返回一个可迭代、可翻页的页面对象，不必自己循环 `page_no`：

```python
page = client.models.list(page_no=1, page_size=10)

for model in page:            # 仅当前页的条目
    ...
page.total_count              # 网关上报的目录总数
page.has_next_page()
page.next_page()              # 末页返回 None

for page in client.models.list(page_size=50).iter_pages():   # 遍历所有页
    ...
```

`AsyncClient` 上请用 `await page.next_page_async()` 和 `async for page in page.iter_pages_async()`。对异步取回的页面调用同步翻页方法会抛出 `TypeError` 并指明该用哪个异步方法，而不是把一个未 await 的 coroutine 交给你。`client.files.list()` 和 `client.images.jobs.list()` 的分页方式相同。

序列化页面请用 `model_dump()`。迭代页面对象得到的是它的**条目**，所以 `dict(page)` 不是读取字段的方式。

`models.list(provider=...)` 是客户端侧过滤：它只收窄每一页的 `models`，而 `total_count` 始终是整个目录的总数。因此翻页走的是未过滤的目录，过滤在每页到达时各自施加。

### 原始响应

传 `raw=True` 可以拿到响应对象本身，且在任何错误检查之前：

```python
resp = client.models.list(raw=True)

resp.status_code
resp.headers                  # 含网关的非标准响应头
resp.request_id
resp.elapsed
resp.json()                   # 解码后的报文体
resp.parse(ModelList)         # 类型化模型，按类型记忆化
```

`raw=True` 会跳过错误检查，所以 4xx/5xx 是返回给你而不是抛异常。事后可以用 `raise_for_status()` 补上这道检查。

`parse(...)` 需要模型类本身，而 v2 的资源模型没有从顶层包再导出——请从它们各自定义的模块导入：

```python
from dashscope.resources.models import ModelList, Model
from dashscope.resources.files import FileList, File
from dashscope.resources._jobs import Job, JobList
from dashscope.resources.embeddings import EmbeddingResponse
```

`resp.parse(...)` 走的是通用信封映射，不会重放资源自己的重塑逻辑——对 `models.list` 而言，网关以裸数组形式下发的页经它解析会得到空目录。若你需要与资源方法完全一致的结果，请用 `resp.json()`。

### 单次请求定制

所有发起 HTTP 请求的资源方法都接受同样的三个逃生舱，用于承载 SDK 尚未建模的东西：

```python
client.chat.completions.create(
    model="qwen-plus",
    messages=["hi"],
    extra_headers={"x-gateway-experiment": "on"},
    extra_query={"debug": "1"},
    extra_body={"parameters": {"top_k": 5}},
)
```

`extra_headers` 位于所有其他层之上——SDK 身份头、客户端默认头、你的 `headers=`、以及单次调用的 `api_key=` / `workspace=`——且大小写不敏感匹配。`extra_body` 对嵌套 dict 做深合并，所以新增一个嵌套字段不会丢掉它的兄弟字段；列表和标量则是整体替换。若请求体不是 JSON 对象（文件上传、裸字节），就无处可合并，此时 `extra_body` 会被丢弃并告警，而不是静默丢失。

`max_retries` 为单次调用收窄或放宽重试预算，所以一个绝不能被重放的请求不再需要派生整个客户端：

```python
client.deployments.list(max_retries=0)          # 只打一次，不重试
client.with_options(max_retries=5)              # 依然有效，作用于整个客户端
```

流式方法四个都接受：`open_stream` 只在还没有任何事件到达你之前重试，所以流中途的失败绝不会被重放。WebSocket 方法（`audio.asr.recognize` / `recognize_file`、`tingwu.realtime`）一个都不接受——那条传输链路根本没有单次请求的 options 通道，加了形参也只会被静默忽略。

### 流式

`stream=True` 返回 `ChatStream`（`AsyncClient` 对应 `AsyncChatStream`），并提供类型化辅助属性：

```python
stream = client.chat.completions.create(model="qwen-plus", messages=["hi"], stream=True)

for text in stream.text_stream:            # 内容增量
    ...
# stream.reasoning_stream                  # 推理增量（思考模型）
# stream.tool_call_stream                  # 工具调用增量
# stream.get_final_message()               # 合并后的 ChatCompletion，含 usage
```

默认每帧是增量的。传入 `incremental_output=False` 可改为接收累积快照（SDK 会替你合并增量）。

思考模型的推理内容走 `.reasoning_stream`，合并后的消息里对应 `message.reasoning_content`。在 `protocol="anthropic"` 下，SDK 还会保留 `message.reasoning_signature` 以及原始的 `thinking` / `redacted_thinking` 块（位于 `message.reasoning_blocks`），因此把 assistant 消息原样回传即可延续 extended thinking。

> **注意：** 流式的重试只到握手为止。SDK 仅在第一个事件到达你之前重试连接失败和可重试的 HTTP 状态码；流一旦打开就绝不会重放，因此中途断流会以异常形式抛出。生产环境请在你自己的重试/退避逻辑中包裹流消费 —— 参见 [`examples/04_real_world_scenarios/production_ready_rag_harness.py`](examples/04_real_world_scenarios/production_ready_rag_harness.py)。

### 错误

> **仍在完善中。** 2.0 的类型化错误体系正在持续开发 —— 可能新增异常类，API 错误码到异常类的映射也可能调整。若需要向前兼容，请捕获基类 `errors.DashScopeError`。

失败默认抛出类型化的 `DashScopeError`（非 2xx 的 HTTP 状态码，以及 HTTP 200 但业务报错，都会归入这里）：

```python
from dashscope import errors

try:
    client.chat.completions.create(model="qwen-plus", messages=["hi"])
except errors.RateLimitError as exc:
    print("被限流：", exc.code, exc.status_code, exc.request_id)
except errors.ContentFilterError as exc:
    print("被内容审核拦截：", exc.message)
except errors.DashScopeError as exc:       # 所有 SDK 错误的基类
    print("请求失败：", exc.code, exc.message)
```

所有异常都派生自 `DashScopeError`，分为两个族：

- **服务端错误** —— `APIStatusError` 之下：`BadRequestError`、`AuthenticationError`、`PermissionDeniedError`、`NotFoundError`、`RequestTooLargeError`、`RateLimitError`、`InternalServerError`、`ServiceUnavailableError`、`GatewayTimeoutError`，以及 `ContentFilterError`（`BadRequestError` 的子类）。
- **客户端侧错误** —— `SdkError` 之下：网络类的 `APIConnectionError` / `APITimeoutError`，以及 WebSocket 族的 `WsEventError`、`WsStateError`、`WsQueueCapacityExceededError`、`WsBinaryOwnerConflictError`。每个都带有稳定的 `sdk.*` 错误码。

HTTP 200 但响应体无法解析成约定信封时，会统一报为 `InternalServerError`，而不是把解析器的异常抛给调用方。

想内联检查错误而不捕获异常？用 `raise_on_error=False` 构建客户端 —— 失败会以正常响应对象返回，带 `is_error=True`、`code`、`message`、`status_code`：

```python
client = dashscope.Client(raise_on_error=False)
resp = client.chat.completions.create(model="qwen-plus", messages=["hi"])
if resp.is_error:
    print(resp.code, resp.message)
```

## 鉴权

SDK 使用 API Key 鉴权，可在[百炼控制台](https://help.aliyun.com/zh/model-studio/get-api-key)获取。可通过以下任一方式提供（优先级由高到低）：

1. **按客户端** —— `dashscope.Client(api_key="sk-xxx")`
2. **全局设置** —— `dashscope.settings.api_key = "sk-xxx"`（对之后创建的客户端生效）
3. **环境变量** —— `export DASHSCOPE_API_KEY="sk-xxx"`
4. **配置文件** —— `~/.dashscope/config.toml` 中的 `api_key`
5. **1.x key 文件** —— 由 `dashscope.save_api_key(...)` 写入的文件（`~/.dashscope/api_key`，或 `DASHSCOPE_API_KEY_FILE_PATH`），作为最低优先级，让既有 1.x 配置继续可用

每次调用还接受请求级的 `api_key=` 覆盖。

> **各地域 API Key 相互独立。** 每个地域签发各自的 Key；使用其他地域的 Key 会返回 `401`。切换 `region` 时请同步更换 `api_key`。

## 配置

配置按层解析 —— **显式参数 → `dashscope.settings` → 环境变量 → `~/.dashscope/config.toml`**。可以在启动时设置一次、按客户端设置，或完全不设置。

**全局设置门面：**

```python
import dashscope

dashscope.settings.api_key = "sk-xxx"
dashscope.settings.workspace = "ws-xxx123"
dashscope.settings.region = "ap-southeast-1"
dashscope.settings.protocol = "openai"
dashscope.settings.timeout = 60.0
dashscope.settings.max_retries = 3
dashscope.settings.log_level = "INFO"
```

**环境变量：**

| 变量 | 设置的对象 | 默认值 |
|----------|------|---------|
| `DASHSCOPE_API_KEY` | API Key | —— |
| `DASHSCOPE_WORKSPACE` | 业务空间 ID（端点子域名） | —— |
| `DASHSCOPE_REGION` | 地域 | `cn-beijing` |
| `DASHSCOPE_PROTOCOL` | `native` / `openai` / `anthropic` | `native` |
| `DASHSCOPE_BASE_URL` | 完全覆盖 HTTP 端点（逃生舱） | —— |
| `DASHSCOPE_HTTP_BASE_URL` | 1.x 的同义覆盖项，作为兜底仍然生效 | —— |
| `DASHSCOPE_WEBSOCKET_BASE_URL` | 覆盖 WebSocket 端点 | 由地域/业务空间推导 |
| `DASHSCOPE_TIMEOUT` | 请求超时（秒） | `300` |
| `DASHSCOPE_MAX_RETRIES` | 自动重试次数 | `2` |
| `DASHSCOPE_STRICT_VALIDATION` | 响应体与类型模型不符时抛错，而不是降级解析 | `false` |
| `DASHSCOPE_HTTP_MAX_CONNECTIONS` | 连接池大小 | `100` |
| `DASHSCOPE_HTTP_MAX_KEEPALIVE_CONNECTIONS` | 连接池保持的 keep-alive 连接数 | `20` |
| `DASHSCOPE_HTTP_KEEPALIVE_EXPIRY` | keep-alive 过期时间（秒） | `5.0` |
| `DASHSCOPE_LOG` | 日志级别 | `WARNING` |
| `DASHSCOPE_CONFIG` | `config.toml` 路径 | `~/.dashscope/config.toml` |
| `DASHSCOPE_API_KEY_FILE_PATH` | 1.x key 文件路径（优先级最低的鉴权层） | `~/.dashscope/api_key` |

三个 `DASHSCOPE_HTTP_*` 连接池变量同样可以在 `settings` 和 `config.toml` 中以 `http_max_connections`、`http_max_keepalive_connections`、`http_keepalive_expiry` 设置。传入自备的 `http_client=` 时，以它为准，上述配置全部被忽略。

默认情况下，若响应体与 SDK 的类型模型不符，会走降级解析——出问题的字段回退到各自的默认值，报文中其余部分照常可用——同时把漂移以 `DEBUG` 级别记录到 `dashscope._logging.parse` 这个 logger。设置 `DASHSCOPE_STRICT_VALIDATION=true`（或 `Client(strict_validation=True)`、`settings.strict_validation = True`、`config.toml` 里的 `strict_validation = true`）则改为抛出 `APIResponseValidationError`，这正是 CI 或契约测试想要的行为。严格校验即使在 `raise_on_error=False` 下也会抛错：那个开关管的是服务端错误，这个管的是解析错误。

一点需要注意：`DEBUG` 低于 SDK 的默认日志级别，所以除非你调高它（见[日志](#日志)），降级解析是无声的——而 `strict_validation` 是让漂移大声失败的唯一手段。类型化解析路径覆盖全部资源，且不止最终的响应对象：流式帧（`apps`、`deployments.stream_events`、`fine_tunes.stream_events`、`audio.tts.http.stream`）和 WebSocket 结果（`audio.asr`）同样逐帧降级，因此单个畸形事件不会在迭代中途抛出 `except DashScopeError` 抓不到的 `pydantic.ValidationError`。

**配置文件**（`~/.dashscope/config.toml`）：

```toml
api_key = "sk-xxx"
workspace = "ws-xxx123"
region = "ap-southeast-1"
protocol = "native"
timeout = 300.0
max_retries = 2
```

### 区域与端点

默认请求发往华北2（北京）网关。当设置了 `workspace` 时，端点会基于业务空间专属的 MaaS 网关 `https://{workspace}.{region}.maas.aliyuncs.com` 构造，每种协议走各自的路径。用 `region=`（或 `DASHSCOPE_REGION` / `settings.region`）指向其他地域：

```python
client = dashscope.Client(region="ap-southeast-1", workspace="ws-xxx123")
# -> https://ws-xxx123.ap-southeast-1.maas.aliyuncs.com/api/v1
```

| 区域 | 地理位置 |
|--------|----------|
| `cn-beijing` | 华北2（北京）—— 默认 |
| `cn-hongkong` | 中国（香港） |
| `ap-southeast-1` | 新加坡 |
| `ap-northeast-1` | 日本（东京） |
| `eu-central-1` | 德国（法兰克福） |
| `us-east-1` | 美国（弗吉尼亚） |

说明：

- **未配置 workspace？** SDK 会回退到传统的共享网关（北京为 `https://dashscope.aliyuncs.com`）并发出 `UserWarning`。这可以正常工作，但为了性能与稳定性，推荐使用业务空间专属网关。
- **region 是 DNS 标签，而非固定白名单。** `region=` 必须是小写 DNS 标签（`cn-beijing`、`ap-southeast-1`……）。配置了 `workspace` 时，任何格式正确的标签都会被接受——新开地域无需升级 SDK 即可使用，未知地域仅发出 `UserWarning`。未配置 `workspace` 时，地域必须有已知的共享网关映射。
- 基于 WebSocket 的实时 API（实时语音、多模态对话）在 `cn-beijing` 与 `ap-southeast-1` 提供。
- 批量推理、模型调优、应用开发目前仅在 `cn-beijing` 与 `ap-southeast-1` 提供。
- `base_url=`（或 `DASHSCOPE_BASE_URL`）会覆盖一切 —— 这是自定义/私有网关的逃生舱，且不要求配置 workspace。
- 1.x 的 `dashscope.set_region(region, workspace_id)` 全局函数对 1.x 模块级 API 仍然有效。

## 能力一览

每项能力都是客户端上的一个资源。同步与异步客户端暴露相同的接口（异步方法用 `await` 调用）—— 只有一个例外：双工 WebSocket 语音会话按设计仅提供同步版本，见下文。

| 能力 | 2.0 资源 | 示例 |
|------------|--------------|---------|
| 文本对话 / 生成 | `client.chat.completions.create(...)` | [`text_generation/chat.py`](examples/01_atomic_capabilities/text_generation/chat.py) |
| 多模态对话（图像、视频） | `client.multimodal.chat.create(...)` | [`multimodal_vision/multimodal_chat.py`](examples/01_atomic_capabilities/multimodal_vision/multimodal_chat.py) |
| 文本向量 | `client.embeddings.create(...)`（批量用 `.jobs`） | [`embeddings/embeddings.py`](examples/01_atomic_capabilities/embeddings/embeddings.py) |
| 多模态向量 | `client.multimodal.embeddings.create(...)` | [`embeddings/`](examples/01_atomic_capabilities/embeddings/) |
| 重排 | `client.rerank.create(...)` | [`rerank/rerank.py`](examples/01_atomic_capabilities/rerank/rerank.py) |
| 决策（System One） | `client.decision.create(...)` | [`decision/decision.py`](examples/01_atomic_capabilities/decision/decision.py) |
| Token 计数 | `client.tokenization.count(...)` | [`text_generation/tokenization.py`](examples/01_atomic_capabilities/text_generation/tokenization.py) |
| 图像生成 | `client.images.generate(...)`（+ `.jobs`） | [`image_video_synthesis/images.py`](examples/01_atomic_capabilities/image_video_synthesis/images.py) |
| 视频生成 | `client.videos.generate(...)`（+ `.jobs`） | [`image_video_synthesis/videos.py`](examples/01_atomic_capabilities/image_video_synthesis/videos.py) |
| 语音识别（ASR） | 录音文件批量：`client.audio.asr.transcribe(...)` / `.jobs`；实时：`client.audio.asr.recognize(...)` | [`audio/asr_file.py`](examples/01_atomic_capabilities/audio/asr_file.py) · [`audio/asr_websocket.py`](examples/01_atomic_capabilities/audio/asr_websocket.py) |
| 语音合成（TTS） | HTTP：`client.audio.tts.http.synthesize(...)` / `.stream(...)`；WebSocket：`client.audio.tts.connect(...)` | [`audio/tts_http.py`](examples/01_atomic_capabilities/audio/tts_http.py) · [`audio/tts_websocket.py`](examples/01_atomic_capabilities/audio/tts_websocket.py) |
| 全模态实时对话 | `client.audio.realtime.connect(...)` | [`audio/realtime_omni.py`](examples/01_atomic_capabilities/audio/realtime_omni.py) |
| 音色与词表管理 | `client.audio.voices` · `.voice_design` · `.vocabularies` · `.phrases` | [`audio/voice_clone.py`](examples/01_atomic_capabilities/audio/voice_clone.py) |
| 会议与音频理解（通义听悟 TingWu） | `client.tingwu.call(...)` / `.realtime(...)` | [`audio/tingwu.py`](examples/01_atomic_capabilities/audio/tingwu.py) |
| 文件 | `client.files.upload/list/get/delete(...)` | [`files/files.py`](examples/01_atomic_capabilities/files/files.py) |
| 模型 | `client.models.list/get(...)` | [`models/models.py`](examples/01_atomic_capabilities/models/models.py) |
| 模型调优 | `client.fine_tunes.create/get/list/wait/cancel/delete(...)` | [`fine_tuning/fine_tunes.py`](examples/01_atomic_capabilities/fine_tuning/fine_tunes.py) |
| 模型部署 | `client.deployments.create/scale/list/delete(...)` | [`fine_tuning/`](examples/01_atomic_capabilities/fine_tuning/) |
| 模型限额与授权 | `client.models.limits.get(model)` / `client.models.permissions.get(model)` / `client.models.is_available(model)` | [`models/model_limits.py`](examples/01_atomic_capabilities/models/model_limits.py) |
| Batch 批量（文件输入） | `client.batches.files.upload(...)` → `client.batches.create/wait/download_output(...)` | [`batch/batch_jobs.py`](examples/01_atomic_capabilities/batch/batch_jobs.py) |
| Batch Chat（单请求排队） | `client.batch_chat.completions.create(...)` | [`batch/batch_chat.py`](examples/01_atomic_capabilities/batch/batch_chat.py) |
| Responses API（可存储、可流式） | `client.responses.create/get/delete(...)`、`.input_items.list(...)` | [`responses/responses.py`](examples/01_atomic_capabilities/responses/responses.py) |
| Conversations（服务端历史） | `client.conversations.create/update/delete(...)`、`.items.list(...)` | [`responses/conversations.py`](examples/01_atomic_capabilities/responses/conversations.py) |
| Anthropic Messages | `client.messages.create(...)`（原生内容块、SSE 流式） | [`messages/anthropic_messages.py`](examples/01_atomic_capabilities/messages/anthropic_messages.py) |
| 模型压缩（量化） | `client.fine_tunes.compress.templates.list(...)` / `.jobs.create/wait/logs(...)` | [`fine_tuning/compress.py`](examples/01_atomic_capabilities/fine_tuning/compress.py) |
| 管控面（只读，RAM 凭证） | `dashscope.management.ManagementClient(...)` —— `.workspaces` / `.api_keys` / `.billing` / `.token_plan`（`pip install 'dashscope[management]'`） | [`02_advanced_engineering/management_client.py`](examples/02_advanced_engineering/management_client.py) |
| 跨地域发现 | `dashscope.RegionRouter(clients, allow_cross_region=True).models.available_regions(model)` | [`02_advanced_engineering/region_router.py`](examples/02_advanced_engineering/region_router.py) |
| Agentic RL | `client.rl`（`.jobs`、`register_functions`、`upload_data`） | [`fine_tuning/reinforcement_learning.py`](examples/01_atomic_capabilities/fine_tuning/reinforcement_learning.py) |
| 百炼应用 | `client.apps.completions.create(...)` | [`applications/apps.py`](examples/01_atomic_capabilities/applications/apps.py) |
| AgentStudio（智能体、会话、记忆） | `client.agentstudio` | [`03_agent_recipes/agentstudio.py`](examples/03_agent_recipes/agentstudio.py) |

几个常见写法：

```python
# 向量
resp = client.embeddings.create(model="text-embedding-v4", input=["你好", "世界"], dimension=1024)
resp.embeddings[0].embedding

# 多模态对话（图像理解）
resp = client.multimodal.chat.create(
    model="qwen3-vl-plus",
    messages=[{"role": "user", "content": [{"image": "https://.../cat.png"}, {"text": "这是什么？"}]}],
)
resp.output_text

# 图像生成（提交 + 等待）；手动控制用 client.images.jobs
job = client.images.generate(model="wanx2.1-t2i-turbo", prompt="一间温馨的花店", size="1024*1024")
if job.succeeded:
    print(job.image_urls)

# HTTP 语音合成：一次 POST，音频以临时下载地址返回
synth = client.audio.tts.http.synthesize(
    "你好，世界", model="cosyvoice-v3-flash", voice="longanhuan", format="pcm",
)
print(synth.audio_url)

# 流式合成按渲染进度返回音频分片
for chunk in client.audio.tts.http.stream(
    "你好，世界", model="cosyvoice-v3-flash", voice="longanhuan", format="pcm",
):
    if chunk.audio:
        ...  # chunk.is_final 标记结束分片

# 百炼应用
resp = client.apps.completions.create(app_id="YOUR_APP_ID", prompt="土豆炖猪脚怎么做？")
resp.text
```

### 异步语音

`AsyncClient` 覆盖 HTTP 形态的语音资源 —— 批量转写 `await client.audio.asr.transcribe(...)`、合成 `client.audio.tts.http.synthesize/.stream`，以及管理类资源（`voices`、`voice_design`、`vocabularies`、`phrases`）。双工 WebSocket 会话（`asr.recognize`、`tts.connect`、`realtime.connect`）按设计只有同步版本；若需在异步应用中使用，请放到线程里运行。

### 单条 WebSocket 上的实时能力

对于时延敏感的实时语音，可以打开一条共享双工 socket，在其上运行多个会话，而不必每个任务都重新握手：

```python
connection = client.ws_connection()
session = client.audio.asr.recognize(model="fun-asr-realtime", connection=connection)
# ……驱动该会话；连接由调用方持有……
connection.close()
```

连接上每个任务都通过有界队列读取（`task_queue_size=`，默认 1024）：消费过慢时只会让该任务以 `errors.WsQueueCapacityExceededError` 失败，既不会无限占用内存缓存音频，也不会拖垮共享的 socket。

## 支持的模型

| 类别 | 示例模型 | 2.0 资源 |
|----------|----------------|--------------|
| 文本生成 | qwen-max、qwen-plus、qwen-turbo | `client.chat` |
| 多模态理解 | qwen3-vl-plus、qwen-omni | `client.multimodal.chat` |
| 文本向量 | text-embedding-v4、text-embedding-v3 | `client.embeddings` |
| 多模态向量 | tongyi-embedding-vision-plus | `client.multimodal.embeddings` |
| 重排 | gte-rerank-v2、qwen3-rerank | `client.rerank` |
| 图像生成 | wanx2.1-t2i-turbo、wan2.6-image | `client.images` |
| 视频生成 | wanx2.1-t2v、wan2.7-i2v | `client.videos` |
| 语音合成（TTS） | cosyvoice-v3-flash、cosyvoice-v1、qwen-tts | `client.audio.tts` |
| 语音识别（ASR） | fun-asr-realtime、paraformer-v1 | `client.audio.asr` |
| 全模态（实时） | qwen-omni-turbo-realtime | `client.audio.realtime` |

最新模型列表请访问[百炼模型广场](https://bailian.console.aliyun.com/)。

## AI 助手：DashScope SDK Expert

SDK 集成了交互式 AI 助手 **DashScope SDK Expert**，由可选依赖 `dashscope-agenticx` 提供。它能直接在终端中解答 SDK/API 问题、生成可运行示例、展示 CLI 用法、诊断错误。

- 直接运行 `dashscope`（不带参数）即可启动助手。首次运行时会提示将 Expert 配置和按领域划分的 Skills 下载到 `./.agenticx/`；之后也可以运行 `agenticx expert download dashscope-sdk-expert` 安装。
- 直接提问代替翻文档 —— 如 `dashscope expert "如何流式输出对话结果"`（一次性提问后退出）。在助手内输入 `/help` 查看可用命令；`dashscope expert --help` 查看全部形式。
- 使用 Python 3.10+ 时，通过 `expert` extra 安装：`pip install "dashscope[expert]"`。需要语音/摄像头输入可加装 `expert-voice` / `expert-camera`，或直接用 `expert-all` 装齐 —— 详见[安装](#安装)一节的 extra 表格。
- 完整使用指南：[DashScope SDK Expert 文档](https://help.aliyun.com/zh/model-studio/dashscope-sdk-expert)。

## 命令行

`pip install -U dashscope` 会安装两个相互独立的命令。`dashscope` 提供按 SDK 资源树设计的 **2.0** 命令；`dashscope1` 提供冻结的 **1.x** 实现：

| 入口 | 实现 | 示例 |
|------|------|------|
| `dashscope` | 2.0，对齐 SDK 资源树 | `chat create`、`apps completions create`、`multimodal chat create`、`rl jobs create`、`rl functions register`、`images jobs create`、`audio asr transcribe`、`agentstudio sessions events send` |
| `dashscope1` | 1.x，调用 1.x SDK | `generation create`、`application create`、`image-synthesis create`、`multimodal-conversation create`、`fine-tunes call`、`agentic-rl run`、`auth login`、`oss upload` |

两套 CLI 不会相互分发命令或转换参数。通过 `dashscope` 运行 1.x 专有命令会返回用法错误，并提示改用 `dashscope1`。两者的模块入口也相互独立：

```bash
python -m dashscope.cli apps completions create ...
python -m dashscope.legacy_1x.cli generation call ...
```

不带参数运行 `dashscope` 会启动 [AI 助手](#ai-助手dashscope-sdk-expert)，而不是 CLI。

完整的 2.0 CLI 命令地图、输出格式、退出码、配置优先级和 CI 配方，见 [`examples/README_zh.md`](examples/README_zh.md) 的命令行章节。

## Shell 命令补全

针对你的 Shell 运行一次对应命令，然后重启 Shell（或重新 source 配置文件）：

| Shell | 安装命令 |
|-------|-----------------|
| **bash** | `dashscope --install-completion bash` |
| **zsh** | `dashscope --install-completion zsh` |
| **fish** | `dashscope --install-completion fish` |

预览补全脚本而不安装：

```shell
dashscope --show-completion bash
```

命令补全通过 2.0 的 `dashscope` 入口安装。

## 日志

通过设置或环境变量配置日志级别：

```python
dashscope.settings.log_level = "INFO"
```

```shell
export DASHSCOPE_LOG="INFO"
```

## 示例

[`examples/`](examples/) 目录是基于 2.0 客户端的生产最佳实践合集，按进阶路径组织：

```
examples/
├── 01_atomic_capabilities/   每项能力的极简可运行速查
├── 02_advanced_engineering/  本地 mock 调试、语义缓存、熔断 + 多地域容灾
├── 03_agent_recipes/         工具调用循环、RAG、MCP server、AgentStudio
├── 04_real_world_scenarios/  端到端生产级 harness（RAG、实时会议、智能客服）
├── 05_cli/                   离线 CLI 输出/错误契约与子进程 CI 示例
└── legacy_1x/                1.x 模块级 API 示例，仅供参考
```

完整指南见 [`examples/README_zh.md`](examples/README_zh.md)，其中包含 CLI 命令地图和 shell/CI 配方。若干旗舰案例与两个 CLI 示例都可完全离线运行，无需 API Key。

## 从 1.x 迁移

1.x 的模块级 API 保持不变且仍被支持 —— 你可以渐进式地采用 2.0。准备好之后，映射关系是一一对应的：

| 1.x | 2.0 |
|-----|-----|
| `Generation.call(model=..., messages=..., result_format="message")` | `client.chat.completions.create(model=..., messages=...)` |
| 先判断 `resp.status_code == HTTPStatus.OK`，再取 `resp.output.choices[0].message.content` | `resp.output_text`（错误默认抛异常） |
| `MultiModalConversation.call(...)` | `client.multimodal.chat.create(...)` |
| `TextEmbedding.call(...)` | `client.embeddings.create(...)` |
| `TextReRank.call(...)` | `client.rerank.create(...)` |
| `ImageSynthesis.call(...)` / `.async_call(...)` | `client.images.generate(...)` / `client.images.jobs` |
| `dashscope.api_key = "sk-xxx"` | `dashscope.Client(api_key=...)` 或 `dashscope.settings.api_key = ...` |
| `dashscope.set_region(region, workspace_id)` | `dashscope.Client(region=..., workspace=...)` |
| OpenAI 兼容通过 `dashscope.aigc.chat_completion.Completions` | `dashscope.Client(protocol="openai")` |

CLI 也遵循同样的拆分 —— 见上方[命令行](#命令行)一节。

### 包布局与兼容策略

2.0 实现直接位于 `dashscope` 根包，原 `dashscope.v2` 命名空间已移除。
AgentStudio 与 FineTune/Agentic RL 的唯一业务核心位于
`dashscope.applications`，其上保留两套薄 Facade：

- 历史 `dashscope.agentstudio` 与 `dashscope.finetune.agentic_rl` 路径继续
  提供 1.x 的方法、返回类型和旧异常；
- `client.agentstudio` 与 `client.rl` 提供 2.0 资源接口、httpx 传输和
  `dashscope.errors` 新异常。

`dashscope.aigc`、`dashscope.client.base_api`、`dashscope.files`、
`dashscope.tokenizers` 等其他旧路径继续通过懒加载别名指向
`dashscope.legacy_1x`。本地 `get_tokenizer` 因此保持 1.x 异常契约；2.0 的远程
分词计数由独立的 `client.tokenization` 资源提供。应用核心目录属于内部实现，
2.0 业务代码应通过主 Client 资源树调用。

历史 Agentic RL 的 `submit_job` 仍返回 `FineTune`，并保留
`cancel/list/get/delete/logs`；2.0 的任务生命周期位于 `client.rl.jobs`，
其工作流错误使用新的 SDK 错误目录。历史 `dashscope.agentstudio.Client`
继续抛旧 `AgentStudioError` 并保留 `raw`，而 `client.agentstudio` 使用新
errors，失败响应通过 `body` 暴露。

> **破坏性变更（2.0 AgentStudio 错误）：** 在 2.0 接口上 ——
> `client.agentstudio`，其异常来自 `dashscope.applications.agentstudio` ——
> `ConflictError` 现在是 `APIStatusError` 的别名，而不再是仅对应 409 的
> 子类，因此 `except ConflictError` 会捕获**所有**状态错误
> （400/401/404/429/5xx），而不仅是冲突。若只关心冲突，请改用
> `err.status_code == 409` 判断。历史路径 `dashscope.agentstudio.ConflictError`
> 未受影响，仍只对应 409。

> **破坏性变更（`submit_job` / realtime WebSocket）：** `submit_job` 会把
> 额外关键字参数直接转发给传输层，因此 1.x 的 `request_timeout=` 改名为
> `timeout=`，且不再接受 `workspace=` / `headers=` / `stream=`（传入任一
> 都会抛 `TypeError`）。realtime WebSocket 错误（`WsStateError`、
> `WsQueueCapacityExceededError`、`WsBinaryOwnerConflictError`）现在继承自
> `DashScopeError` 而非 `RuntimeError`，因此裸 `except RuntimeError` 不再能
> 捕获它们 —— 请改捕获 `errors.DashScopeError`（或具体的错误类）。

`dashscope.save_api_key` 现在来自 `dashscope._config`，仍接受可选的 key
文件路径，并会展开 `~`、创建缺失的父目录、按 UTF-8 写入。当前客户端使用
独立的 `dashscope._logging` logger 层级，不会重新配置共享的 `dashscope`
根 logger。

### 开发测试

```bash
python -m pytest tests --ignore=tests/legacy_1x -q  # 当前实现
python -m pytest tests/legacy_1x -q                 # 归档兼容套件
python -m pytest tests -q                           # 全量
```

当前实现的 coverage 使用 `coverage run -m pytest tests --ignore=tests/legacy_1x`，随后执行 `coverage report -m`。

## 许可证

本项目采用 Apache License (Version 2.0) 许可证。
