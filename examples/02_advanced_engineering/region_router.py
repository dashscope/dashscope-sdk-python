# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 cross-region discovery example: which regions serve
a model, via RegionRouter over explicit per-region Clients.

Discovery only -- no inference routing and no automatic cross-region
fallback. Disabled by default: allow_cross_region=True is an explicit
opt-in, and cross-border data compliance is the user's sole
responsibility.
"""

import os

import dashscope

# Authentication: each per-region client reads the API key from the
# DASHSCOPE_API_KEY environment variable by default; supply per-region
# keys explicitly when they differ (region/workspace/key are one unit).
MODEL = os.environ.get("DASHSCOPE_MODEL", "qwen3.7-plus")


if __name__ == "__main__":
    # One Client per region, supplied explicitly -- the SDK never
    # guesses another region's credential or workspace.
    bj = dashscope.Client(region="cn-beijing")
    sg = dashscope.Client(region="ap-southeast-1")

    # Opt in explicitly; construction warns about cross-border
    # compliance. Keys must match each client's own config.region.
    router = dashscope.RegionRouter(
        clients={"cn-beijing": bj, "ap-southeast-1": sg},
        allow_cross_region=True,
    )

    # Probe each region's own catalog for the model
    print("----- available regions -----")
    availability = router.models.available_regions(MODEL)
    print(f"{MODEL} available in: {availability.available_in}")

    # Per-region detail: a failed region query is an attributable
    # error entry, distinct from "not in this region's catalog"
    print("----- per-region detail -----")
    for region, info in availability.regions.items():
        if info.error:
            print(f"{region}: ERROR {info.error}")
        else:
            print(f"{region}: available={info.available}")


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   There is no automatic fallback: decide yourself what to do when a
#   region errors or lacks the model, and re-issue inference against
#   the chosen region's own Client.
# -------------------------------------------------------------
