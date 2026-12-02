---
description: "上传训练文件、跟踪微调任务，并查询或部署模型。"
---
# 文件与微调

1. 按基础模型要求准备训练数据。用 `client.files.upload(file_path=..., purpose="fine-tune")` 上传并保存返回的 `file_id`。
2. 将 ID 作为 `training_file_ids` 传给 `client.fine_tunes.create(...)`。保存返回的 `job_id`，方便把提交和监控放在不同进程。
3. 用 `client.fine_tunes.get(job_id)` 查询单次状态，或用 `wait(job_id)` 轮询。进入下一步前确认任务终态；本地等待中断时不要直接重提。

## 按任务选资源

| 资源 | 用途 |
| --- | --- |
| `client.files` | 上传、列出、查询、删除文件。[文件示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/files/files.py)会清理演示上传，已删除的 ID 不能用于后续训练。 |
| `client.fine_tunes` | 列出和查询微调任务。[微调示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/fine_tuning/fine_tunes.py)默认只读；准备好训练文件后再按注释启用真实训练。 |
| `client.models` / `client.deployments` | 查询模型 ID、独立管理部署。见[资源参考](../reference/resources.md)。 |
| `client.rl` / `AgenticRL` | 管理强化学习的任务、数据集和函数，或编写自定义 reward 和 rollout。见 [Agentic RL 参考](../reference/agentic-rl.md)。 |

训练和部署可能计费。建议使用测试工作空间，只清理自己创建且不再需要的资源。
