---
description: "处理类型化异常，使用本地诊断并判断什么情况下适合重试。"
---
# 错误与诊断

请求失败时，SDK 默认抛出 `DashScopeError` 的子类。排查时记录 `code`、`status_code` 和 `request_id`；不要把凭据或原始请求与响应体写到共享日志。

```python
from dashscope import Client, DashScopeError
from dashscope.devkit.diagnosis import render

try:
    with Client() as client:
        result = client.chat.completions.create(
            model="qwen-plus", messages=[{"role": "user", "content": "你好"}],
        )
        print(result.output_text)
except DashScopeError as exc:
    print(exc.code, exc.status_code, exc.request_id)
    diagnosis = exc.diagnosis
    if diagnosis is not None:
        print(render(diagnosis, lang="zh"))
```

## 按现象处理

| 现象 | 先做什么 |
| --- | --- |
| 401 或 403 | 核对密钥、地域、工作空间及模型权限，不要反复重试无效凭据。 |
| 429 | 减少并发并遵循服务端退避；加应用层重试前先检查 SDK 的 `max_retries`。 |
| 请求发出前出现 `ValueError` | 核对本地参数及[配置](configuration.md)，不一定是服务端错误。 |
| 收到首个分片后断流 | 底层传输异常可能直接传播。SDK 不自动续传；应用需决定如何保留已输出内容，避免盲目重复执行工具或提交任务。 |

诊断在本地运行，可能没有规则命中。详细类型见[异常层级](../reference/errors.md)，在离线环境复现错误处理可用[本地 Mock 调试](local-mock.md)。
