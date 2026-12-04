---
description: "从第一个对话到完整应用：按能力查找 Python SDK 示例，并区分离线运行和真实调用。"
---
# 示例中心

先跑通一个程序，再看对应专题指南，了解它用了哪些 SDK 能力。示例随 SDK 源码维护，建议选用与目标 SDK 版本匹配的 checkout 或 tag。完整脚本和运行要求见[仓库示例目录](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/README_zh.md)。

## 跑通第一个示例

克隆 [Python SDK 仓库](https://github.com/dashscope/dashscope-sdk-python)，在根目录创建虚拟环境并安装当前 checkout：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

=== "离线：成功与异常"

    ```bash
    python examples/02_advanced_engineering/local_mock_debugging.py
    ```

    不需要 API Key，不请求云端。先看输出文本与 Token 用量，再看类型化异常和不抛异常时的错误响应。原理见[本地 Mock 调试](guides/local-mock.md)。

=== "真实服务：对话与流式"

    ```bash
    export DASHSCOPE_API_KEY="<your-api-key>"
    python examples/01_atomic_capabilities/text_generation/chat.py
    ```

    先看到完整回答，再看到逐段输出。如需替换成工作空间支持的模型，设置 `DASHSCOPE_MODEL`，其他选项见[配置](guides/configuration.md)。真实调用可能计费。

## 按能力找代码

| 我想做什么 | 先看哪个示例 | 对应指南 |
| --- | --- | --- |
| 对话、流式输出或异步调用 | [对话脚本](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/text_generation/chat.py) | [对话与流式](guides/chat.md)、[异步客户端](guides/async.md) |
| 对图片提问 | [多模态对话](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/multimodal_vision/multimodal_chat.py) | [多模态](guides/multimodal.md) |
| 检索知识并对候选重排 | [向量化](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/embeddings/embeddings.py)、[重排](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/rerank/rerank.py) | [向量化与重排](guides/embeddings-rerank.md) |
| 生成图像或视频并跟踪任务 | [图像](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/images.py)、[视频](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/image_video_synthesis/videos.py) | [图像与视频](guides/images-videos.md) |
| 合成、转写或接入实时语音 | [语音示例目录](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/README.md) | [语音](guides/audio.md)、[Qwen Live](guides/qwen-live-python-sdk.md) |
| 上传数据或跟踪微调 | [文件](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/files/files.py)、[微调](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/fine_tuning/fine_tunes.py) | [文件与微调](guides/files-finetunes.md) |
| 统计 Token 或运行托管智能体 | [Token 计数](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/text_generation/tokenization.py)、[AgentStudio](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio.py) | [分词器](guides/tokenization.md)、[AgentStudio](guides/agentstudio.md) |
| 运行沙箱、Harness Agent 或原生 Web UI | [沙箱生命周期](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox.py)、[沙箱 Agent](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_agent.py)、[沙箱 Web UI](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_web_ui.py) | [AgentStudio](guides/agentstudio.md) |

百炼应用、决策模型、听悟和模型列表另见[能力速查示例](guides/recipes.md)。

## 从一次调用走向完整应用

| 层次 | 学习重点 |
| --- | --- |
| `01_atomic_capabilities` | 一次学一个能力，重点看请求参数、返回字段和运行前提。 |
| `02_advanced_engineering` | 学习[离线 Mock](guides/local-mock.md)、[客户端缓存](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/02_advanced_engineering/client_side_cache.py)、[熔断与故障切换](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/02_advanced_engineering/circuit_breaker_retry.py)。 |
| `03_agent_recipes` | 把多个 SDK 调用组合成[工具调用循环](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/tool_call_loop.py)、[RAG](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/rag_expert_system.py)、MCP 演示或托管智能体。 |
| `04_real_world_scenarios` | 阅读[完整场景](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/04_real_world_scenarios/README.md)：RAG、会议转写、工单分诊默认离线，客服场景需要真实服务。 |
| `05_cli` | 参考[命令行指南](cli.md)和 [Shell / CI 示例](https://github.com/dashscope/dashscope-sdk-python/tree/main/examples/05_cli)，学习机器可读输出、退出码与自动化集成。 |

例如，执行 `python examples/04_real_world_scenarios/production_ready_rag_harness.py`，可离线观察检索、流式回答和故障切换。会创建云端资源的示例请使用测试工作空间。`legacy_1x` 是归档；新项目优先用当前示例，维护旧代码时再看[迁移指南](migration.md)。
