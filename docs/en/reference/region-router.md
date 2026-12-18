---
description: "API reference for explicit cross-region model discovery: RegionRouter, ModelAvailability and RegionModelInfo."
---
# Cross-Region Discovery

`RegionRouter` aggregates several **per-region Clients that you supply
explicitly** — the SDK never guesses another region's credential or
workspace. It answers "which regions serve this model" by probing each
client's own catalog.

It is **discovery only**:

- It does **not** route or replay inference requests.
- There is **no automatic cross-region fallback** — a region that
  errors is reported as an error entry, never silently skipped or
  retried elsewhere.
- **Disabled by default**: constructing a router requires an explicit
  `allow_cross_region=True` opt-in, which warns that cross-border data
  compliance is the user's sole responsibility.

Keys must be safe DNS region labels matching each client's own
`config.region`; values must be `Client` (or `AsyncClient`) instances.

## Example

```python
from dashscope import Client, RegionRouter

bj = Client(region="cn-beijing")
sg = Client(region="ap-southeast-1")

router = RegionRouter(
    clients={"cn-beijing": bj, "ap-southeast-1": sg},
    allow_cross_region=True,
)
availability = router.models.available_regions("qwen-plus")
print(availability.available_in)  # e.g. ['cn-beijing', 'ap-southeast-1']
```

??? example "Full runnable example: region_router.py (auto-synced)"
    ```python
    --8<-- "examples/02_advanced_engineering/region_router.py"
    ```

## Classes

::: dashscope.region_router.RegionRouter

::: dashscope.region_router.AsyncRegionRouter

::: dashscope.region_router.ModelAvailability

::: dashscope.region_router.RegionModelInfo

## See also

- [Models — limits & permissions](resources.md#models) — per-region quota and
  authorization reads.
- [Client](client.md) — region/endpoint configuration.