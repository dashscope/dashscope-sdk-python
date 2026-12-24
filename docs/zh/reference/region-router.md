---
description: "显式跨地域模型发现 API 参考：RegionRouter、ModelAvailability 与 RegionModelInfo。"
---
# 跨地域发现（RegionRouter）

`RegionRouter` 聚合多个**由调用方显式提供的分地域 Client** ——
SDK 绝不会猜测其他地域的凭证或工作空间。它通过探测每个 Client
自己的模型目录来回答"哪些地域提供该模型"。

它**仅做发现**：

- **不**路由或重放推理请求。
- **没有自动跨地域回退** —— 某地域查询出错时会作为错误条目上报，
  绝不会被静默跳过或在其他地域重试。
- **默认禁用**：构造 router 必须显式传入 `allow_cross_region=True`，
  同时会警告跨境数据合规完全由用户自行负责。

键必须是安全的 DNS 地域标签，且与对应 Client 自身的
`config.region` 一致；值必须是 `Client`（或 `AsyncClient`）实例。

## 示例

```python
from dashscope import Client, RegionRouter

bj = Client(region="cn-beijing")
sg = Client(region="ap-southeast-1")

router = RegionRouter(
    clients={"cn-beijing": bj, "ap-southeast-1": sg},
    allow_cross_region=True,
)
availability = router.models.available_regions("qwen-plus")
print(availability.available_in)  # 例如 ['cn-beijing', 'ap-southeast-1']
```

??? example "完整可运行示例：region_router.py（自动同步）"
    ```python
    --8<-- "examples/02_advanced_engineering/region_router.py"
    ```

## 类

::: dashscope.region_router.RegionRouter

::: dashscope.region_router.AsyncRegionRouter

::: dashscope.region_router.ModelAvailability

::: dashscope.region_router.RegionModelInfo

## 另请参阅

- [模型限额与授权](resources.md#models) —— 分地域的配额与授权查询。
- [客户端（Client）](client.md) —— 地域/端点配置。