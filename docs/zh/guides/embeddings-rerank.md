---
description: "用文本向量和文档重排构建两阶段检索。"
---
# 向量化与重排

向量化把文本变成可建立索引的向量；重排按用户的实际问题给一小批候选文档打分。通常先用向量召回，再用重排精选，不必把整套语料发给 `rerank.create()`。

```python
from dashscope import Client

documents = ["如何轮换工作空间的 API Key", "如何配置视频输出"]
with Client() as client:
    vectors = client.embeddings.create(model="text-embedding-v4", input=documents)
    print([len(item.embedding) for item in vectors.embeddings])

    ranked = client.rerank.create(
        model="gte-rerank-v2", query="如何更换密钥？",
        documents=documents, top_n=1,
    )
    for item in ranked.results:
        print(documents[item.index], item.relevance_score)
```

建立索引和查询时使用相同的向量模型和维度。`item.index` 是本次传入的 `documents` 中的位置，不是全局文档 ID。大批输入已存成文件时，参阅[资源 API](../reference/resources.md)中的 `embeddings.jobs`。

[RAG 示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/rag_expert_system.py)串起召回 → 重排 → 回答；独立能力脚本见[示例中心](../examples.md)。
