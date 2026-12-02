---
description: "设置 Python 客户端的密钥、地域、工作空间、端点、超时与重试。"
---
# 配置

配置按「客户端显式参数 → 进程级 `dashscope.settings` 覆盖 → 环境变量 → `~/.dashscope/config.toml` → 默认值」解析。API Key 还可回退到本地保存的密钥文件。用 `DASHSCOPE_CONFIG` 可指定其他 TOML 文件。

| 参数 | 环境变量 | 用途 |
| --- | --- | --- |
| `api_key` | `DASHSCOPE_API_KEY` | 从密钥管理系统注入，不提交到仓库。 |
| `workspace`、`region` | `DASHSCOPE_WORKSPACE`、`DASHSCOPE_REGION` | 选择密钥所属的工作空间和地域；工作空间参与默认端点解析。 |
| `base_url` | `DASHSCOPE_BASE_URL` | 覆盖 HTTP 网关。WebSocket 调用单独配置 `DASHSCOPE_WEBSOCKET_BASE_URL`，或向相应会话 API 传入 `ws_url`。 |
| `protocol` | `DASHSCOPE_PROTOCOL` | 选择[对话协议适配器](../reference/protocols.md)。 |
| `timeout`、`max_retries` | `DASHSCOPE_TIMEOUT`、`DASHSCOPE_MAX_RETRIES` | 设置超时（秒）和重试次数，设为 `0` 禁用重试。 |

## 用 TOML 保存非敏感默认值

```toml
region = "cn-beijing"
workspace = "your-workspace-id"
timeout = 30
max_retries = 2
```

密钥继续通过 `DASHSCOPE_API_KEY` 注入。某个工作流需要不同超时时，可以新建 `Client`，或用 `with_options(timeout=...)` 派生客户端；派生客户端如果共享连接池，不应比原客户端活得更久。

如果请求发到了错误端点，改 TOML 前先检查显式参数、进程设置和环境变量。`dashscope.set_region()` 只影响旧版配置，不影响 `Client` / `AsyncClient`。参阅[客户端 API](../reference/client.md)与[错误与诊断](errors.md)。
