# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 management-plane example: read-only RAM OpenAPI
queries via ManagementClient (workspaces / API keys / billing /
TokenPlan).

Requires the optional extra:  pip install 'dashscope[management]'
Credentials are Alibaba Cloud AK/STS (NOT the DashScope API key):
the default credential chain reads ALIBABA_CLOUD_ACCESS_KEY_ID /
ALIBABA_CLOUD_ACCESS_KEY_SECRET (or pass access_key_id=... explicitly).
"""

try:
    from dashscope.management import ManagementClient
except ImportError as exc:
    raise SystemExit(
        "This example needs the optional management extra: "
        "pip install 'dashscope[management]'",
    ) from exc


if __name__ == "__main__":
    # region selects modelstudio.{region}.aliyuncs.com; credentials
    # resolve through the official chain (env, IMDS, ...). A partial
    # explicit AK raises instead of silently using ambient identity.
    mgmt = ManagementClient(region="cn-beijing")

    # Workspaces (nextToken cursor pagination)
    print("----- list workspaces -----")
    page = mgmt.workspaces.list()
    for ws in page.items:
        print(f"workspace_id={ws.workspace_id}, name={ws.workspace_name}")

    # API keys of the account/workspace (secrets are redacted in logs)
    print("----- list api keys -----")
    keys = mgmt.api_keys.list()
    for key in keys.items:
        print(f"api_key_id={key.api_key_id}")

    # Billing overview for a month, and the daily trend
    print("----- billing overview -----")
    overview = mgmt.billing.overview(bill_month="2026-11")
    print(f"request_id={overview.request_id}")

    # TokenPlan account state (seats / members / subscription are
    # under mgmt.token_plan.* -- all read-only in this revision)
    print("----- token plan account -----")
    account = mgmt.token_plan.account.get()
    print(account)

    mgmt.close()


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   The management envelope is camelCase with code="200" on success;
#   errors raise typed exceptions (raise_on_error=True by default).
#   Write operations are high-risk and deferred from this revision.
# -------------------------------------------------------------
