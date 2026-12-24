---
description: "API reference for the RAM management plane: ManagementClient, workspaces, API keys, billing and TokenPlan reads."
---
# Management (RAM OpenAPI)

`dashscope.management` is the **control-plane** client for the
ModelStudio `2026-02-10` RAM OpenAPI — signed with Alibaba Cloud
AK/STS credentials (ACS3-HMAC-SHA256), not the DashScope API key used
by the inference `Client`.

It targets **backend services of ToB self-service business systems**:
construct one client per tenant credential and query workspaces, API
keys, billing and TokenPlan server-side, without logging into the
Alibaba Cloud console.

This revision is **read-only**: workspace / API-key / billing /
TokenPlan reads. Write operations are high-risk and deferred.

## Installation

An optional extra — the core `dashscope` package never imports it:

```bash
pip install 'dashscope[management]'
```

This pulls in `alibabacloud_credentials` (the credential chain) and
`alibabacloud_openapi_util` (V3 signing).

## Credentials

Resolution precedence: a pre-built `credential` client, then an
explicit `config` dict, then explicit `access_key_id` /
`access_key_secret` (with `security_token` selecting STS), then the
library default chain (environment, IMDS, ...). A *partial* explicit AK
(id without secret, or a lone token) raises instead of falling through
to ambient host credentials.

## Example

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

??? example "Full runnable example: management_client.py (auto-synced)"
    ```python
    --8<-- "examples/02_advanced_engineering/management_client.py"
    ```

## Operations (read-only)

| Namespace | Methods |
| --- | --- |
| `workspaces` | `list` |
| `workspaces.models` | `list` |
| `workspaces.model_limits` | `list` |
| `workspaces.model_permissions` | `list` |
| `api_keys` | `list`, `get` |
| `billing` | `overview`, `trend` |
| `token_plan.account` | `get` |
| `token_plan.members` | `list` |
| `token_plan.seats` | `list`, `stats` |
| `token_plan.subscription` | `stats` |
| `token_plan.shared_packages` | `list` |

`modelstudio/*` lists paginate with `next_token` / `max_results`
(`TokenPage`); TokenPlan member/seat/shared-package lists use
page-number pagination (`OrgMemberPage`, `SeatPage`,
`SharedPackagePage`).

## Client classes

::: dashscope.management.client.ManagementClient

::: dashscope.management.client.AsyncManagementClient

::: dashscope.management.client.ManagementConfig

::: dashscope.management._credentials.CredentialResolver

## Resource classes

::: dashscope.management.workspaces.Workspaces

::: dashscope.management.workspaces.AsyncWorkspaces

::: dashscope.management.api_keys.ApiKeys

::: dashscope.management.api_keys.AsyncApiKeys

::: dashscope.management.billing.Billing

::: dashscope.management.billing.AsyncBilling

::: dashscope.management.token_plan.TokenPlan

::: dashscope.management.token_plan.AsyncTokenPlan

## Response models

::: dashscope.management.types.Workspace

::: dashscope.management.types.ManagementModel

::: dashscope.management.types.ModelLimit

::: dashscope.management.types.ModelPermission

::: dashscope.management.types.ApiKey

::: dashscope.management.types.BillingOverview

::: dashscope.management.types.BillingTrend

::: dashscope.management.types.TokenPlanAccount

::: dashscope.management._pagination.TokenPage

## Errors and redaction

The management envelope is camelCase and carries `code="200"` on
success, so it uses its own parser instead of the inference-side
`check_response`. Secrets in logs and error bodies are masked.

::: dashscope.management._errors.Envelope

::: dashscope.management._errors.check_management_response

::: dashscope.management._redaction.SecretRedactionFilter

## See also

- [Models — limits & permissions](resources.md#models) — the API-key
  data-plane reads under `client.models`.
- [Client](client.md) — the inference client.