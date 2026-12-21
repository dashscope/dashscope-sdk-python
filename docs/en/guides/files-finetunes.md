---
description: "Upload a training file, track a fine-tuning job, and discover or deploy models."
---
# Files and fine-tuning

1. Prepare training data in the format required by the base model. Upload it with `client.files.upload(file_path=..., purpose="fine-tune")` and save the returned `file_id`.
2. Use the ID as `training_file_ids` in `client.fine_tunes.create(...)`. Save the returned `job_id` so submission and monitoring can run in different processes.
3. Use `client.fine_tunes.get(job_id)` to check one job or `wait(job_id)` to poll it. Check its terminal status before proceeding; do not resubmit simply because a local wait was interrupted.

## Choose the right resource

| Resource | Use it to… |
| --- | --- |
| `client.files` | Upload, list, inspect, and remove files. The [files example](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/files/files.py) deletes its demo upload; do not reuse that deleted ID for training. |
| `client.fine_tunes` | List or inspect tuning jobs, then opt in to actual training using the [fine-tuning example](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/fine_tuning/fine_tunes.py). The default path only lists and reads jobs. |
| `client.models` / `client.deployments` | Discover model IDs and manage deployments separately from training. See the [resource reference](../reference/resources.md). |
| `client.rl` / `AgenticRL` | Manage RL datasets, functions and jobs or implement custom rewards and rollouts. See the [Agentic RL reference](../reference/agentic-rl.md). |

Running training or deployment can incur charges. Use a test workspace, and delete only the resources you created after they are no longer needed.
