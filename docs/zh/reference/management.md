---
description: "RAM 管控面 API 参考：ManagementClient、工作空间、API Key、账单与 TokenPlan 只读查询。"
---
# 管控面（RAM OpenAPI）

`dashscope.management` 是 ModelStudio `2026-02-10` RAM OpenAPI 的
**管控面**客户端 —— 使用阿里云 AK/STS 凭证签名
（ACS3-HMAC-SHA256），而非推理 `Client` 使用的 DashScope API Key。

面向 **ToB 自助业务系统的后端服务**：为每个租户凭证构造一个客户端，
无需登录阿里云控制台，即可在服务端自助查询工作空间 / API Key / 账单 /
TokenPlan。

当前版本为**只读**：工作空间 / API Key / 账单 / TokenPlan 查询。
写操作风险较高，暂缓提供。

## 安装

可选 extra —— 核心 `dashscope` 包不会导入该模块：

```bash
pip install 'dashscope[management]'
```

会引入 `alibabacloud_credentials`（凭证链）与
`alibabacloud_openapi_util`（V3 签名）。

## 凭证

解析优先级：预构建的 `credential` 客户端 > 显式 `config` 字典 >
显式 `access_key_id` / `access_key_secret`（附带 `security_token`
时选择 STS）> 库默认凭证链（环境变量、IMDS 等）。显式 AK *不完整*
（只有 id 没有 secret，或只有 token）会直接报错，而不会静默回退到
宿主机环境凭证。

## 示例

```python
from dashscope.management import ManagementClient

mgmt = ManagementClient(region="cn-beijing")

page = mgmt.workspaces.list()
for ws in page.items:
    print(ws.workspace_id, ws.workspace_name)

keys = mgmt.api_keys.list()
overview = mgmt.billing.overview(bill_month="2026-11")
account = mgmt.token_plan.account.get()

mgmt.close()
```

??? example "完整可运行示例：management_client.py（自动同步）"
    ```python
    --8<-- "examples/02_advanced_engineering/management_client.py"
    ```

## 操作一览（只读）

| 命名空间 | 方法 |
| --- | --- |
| `workspaces` | `list` |
| `workspaces.models` | `list` |
| `workspaces.model_limits` | `list` |
| `workspaces.model_permissions` | `list` |
| `api_keys` | `list`、`get` |
| `billing` | `overview`、`trend` |
| `token_plan.account` | `get` |
| `token_plan.members` | `list` |
| `token_plan.seats` | `list`、`stats` |
| `token_plan.subscription` | `stats` |
| `token_plan.shared_packages` | `list` |

`modelstudio/*` 列表使用 `next_token` / `max_results` 游标分页
（`TokenPage`）；TokenPlan 成员/席位/共享包列表使用页码分页
（`OrgMemberPage`、`SeatPage`、`SharedPackagePage`）。

## 客户端类

::: dashscope.management.client.ManagementClient

::: dashscope.management.client.AsyncManagementClient

::: dashscope.management.client.ManagementConfig

::: dashscope.management._credentials.CredentialResolver

## 资源类

::: dashscope.management.workspaces.Workspaces

::: dashscope.management.workspaces.AsyncWorkspaces

::: dashscope.management.api_keys.ApiKeys

::: dashscope.management.api_keys.AsyncApiKeys

::: dashscope.management.billing.Billing

::: dashscope.management.billing.AsyncBilling

::: dashscope.management.token_plan.TokenPlan

::: dashscope.management.token_plan.AsyncTokenPlan

## 响应模型

::: dashscope.management.types.Workspace

::: dashscope.management.types.ManagementModel

::: dashscope.management.types.ModelLimit

::: dashscope.management.types.ModelPermission

::: dashscope.management.types.ApiKey

::: dashscope.management.types.BillingOverview

::: dashscope.management.types.BillingTrend

::: dashscope.management.types.TokenPlanAccount

::: dashscope.management._pagination.TokenPage

## 错误与脱敏

管控面响应为 camelCase 扁平信封，成功时携带 `code="200"`，因此使用
独立解析器，而非推理侧的 `check_response`。日志与错误体中的密钥
会被脱敏。

::: dashscope.management._errors.Envelope

::: dashscope.management._errors.check_management_response

::: dashscope.management._redaction.SecretRedactionFilter

## 另请参阅

- [模型限额与授权](resources.md#models) —— `client.models` 下基于
  API Key 的数据面只读查询。
- [客户端（Client）](client.md) —— 推理客户端。