---
description: "Configure the key, region, workspace, endpoint, timeout, and retries for the Python client."
---
# Configuration

Options resolve in this order: explicit client arguments → process-level `dashscope.settings` overrides → environment variables → `~/.dashscope/config.toml` → defaults. For the API key, the saved key file is a final fallback. Set `DASHSCOPE_CONFIG` to choose a different TOML file.

| Set | Environment | When to use it |
| --- | --- | --- |
| `api_key` | `DASHSCOPE_API_KEY` | Supply a key from your secret store; don't commit it. |
| `workspace`, `region` | `DASHSCOPE_WORKSPACE`, `DASHSCOPE_REGION` | Target the workspace and region associated with your key. The workspace is used to resolve default endpoints. |
| `base_url` | `DASHSCOPE_BASE_URL` | Override the HTTP endpoint for a custom gateway. For WebSocket calls, configure `DASHSCOPE_WEBSOCKET_BASE_URL` separately or pass `ws_url` to the relevant session API. |
| `protocol` | `DASHSCOPE_PROTOCOL` | Choose a [chat protocol adapter](../reference/protocols.md). |
| `timeout`, `max_retries` | `DASHSCOPE_TIMEOUT`, `DASHSCOPE_MAX_RETRIES` | Set a timeout in seconds and a retry count. Set retries to `0` to disable them. |

## Keep non-secret defaults in TOML

```toml
region = "cn-beijing"
workspace = "your-workspace-id"
timeout = 30
max_retries = 2
```

Keep your API key in `DASHSCOPE_API_KEY`. For a different timeout in one workflow, set it on a new `Client` or derive a client with `with_options(timeout=...)`. Keep derived clients inside the original lifetime if they share its connection pool.

If a request targets the wrong endpoint, check explicit arguments, process overrides and environment variables before editing TOML. `dashscope.set_region()` applies only to legacy configuration, not `Client` or `AsyncClient`. See the [client API](../reference/client.md) and [errors and diagnosis](errors.md).
