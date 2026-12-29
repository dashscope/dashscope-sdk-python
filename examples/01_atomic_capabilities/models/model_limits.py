# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 model limits & permissions example: read-only quota
and authorization state for the current region/workspace.

Use these to plan concurrency (realtime vs Batch) and to diagnose
authorization before an inference permission error. Updating limits
or granting authorization are management-plane writes (see
02_advanced_engineering/management_client.py for the RAM reads).
"""

import os

import dashscope

# Authentication: the client reads the API key from the
# DASHSCOPE_API_KEY environment variable by default; you can also
# pass it explicitly via dashscope.Client(api_key="sk-xxx").
MODEL = os.environ.get("DASHSCOPE_MODEL", "qwen3.7-plus")


if __name__ == "__main__":
    client = dashscope.Client()

    # Availability probe against the current region's catalog
    # (never queries other regions implicitly)
    print("----- is_available -----")
    print(f"{MODEL}: {client.models.is_available(MODEL)}")

    # Rate-limit quotas: account-level (model_limit) and
    # workspace-level (workspace_limit) RPM/QPS and token caps
    print("----- list model limits -----")
    quotas = client.models.limits.list(page_no=1, page_size=10)
    for quota in quotas.items:
        print(f"model={quota.model}")

    print("----- get one model's quota -----")
    quota = client.models.limits.get(MODEL)
    print(f"model_limit={quota.model_limit}")
    print(f"workspace_limit={quota.workspace_limit}")

    # Authorization state: AUTHORIZABLE (default) or AUTHORIZED;
    # action (currently only INFERENCE) filters the AUTHORIZED view
    print("----- list model permissions -----")
    perms = client.models.permissions.list(authorization_scope="AUTHORIZED")
    for perm in perms.items:
        print(f"model={perm.model}")

    print("----- get one model's permission -----")
    perm = client.models.permissions.get(MODEL)
    print(f"model={perm.model}")


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   Check quotas before scaling concurrency instead of waiting for a
#   429; cross-region availability: 02_advanced_engineering/region_router.py.
# -------------------------------------------------------------
