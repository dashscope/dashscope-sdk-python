---
description: "不请求云端也能运行 Python SDK，按调试目标选择静态 Mock、回放或注入传输层。"
---
# 本地 Mock 调试

从无需 API Key、也不发网络请求的离线示例开始。在[已安装 SDK](../examples.md) 的仓库根目录执行：

```bash
python examples/02_advanced_engineering/local_mock_debugging.py
```

示例通过 `Client(http_client=...)` 注入 `httpx.MockTransport`：验证成功响应解析、错误请求抛出类型化异常，以及设置 `raise_on_error=False` 后读取错误响应。测试需要自定义返回体或状态码时，可复用这一做法。

## 按目标选 Mock 模式

| 目标 | 设置 | 边界 |
| --- | --- | --- |
| 不用录制文件，验证对话或多模态解析 | `dashscope.enable_dev_mock("static")` | 仅合成对话和多模态响应，不模拟工具或任务状态机。 |
| 离线回放已录制的 HTTP 请求 | `dashscope.enable_dev_mock("replay", "fixture.jsonl")` | 未命中抛出 `DevMockMiss`，不会回退到网络。 |
| 录制真实 HTTP 响应供回放 | `dashscope.enable_dev_mock("record", "fixture.jsonl")` | 会请求真实服务，可能计费。 |
| 仅控制某个测试客户端的响应 | `httpx.MockTransport` | 响应来自自定义 handler，不改 SDK 全局开关。 |

Dev mock 开关影响整个进程；在代码里打开后，可在 `finally` 中调用 `disable_dev_mock()` 恢复。它不会拦截 WebSocket 语音。共享录制文件前检查密钥和敏感内容：脱敏器不会修改原始 SSE 或二进制负载。录制与脱敏细节见[开发工具参考](../reference/devkit.md)。

所有 DevKit Mock 模式都禁用沙箱签名上传（`template_files.prepare_upload` 和 `upload_content`），避免签名 URL 写入录制文件，也避免离线回放发起真实 PUT。测试这条链路时请注入 `httpx.MockTransport`。
