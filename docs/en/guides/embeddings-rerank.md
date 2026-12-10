---
description: "Build a two-stage retrieval pipeline with text embeddings and document reranking."
---
# Embeddings and rerank

Embeddings turn texts into vectors for indexing and candidate retrieval. Reranking scores a short list of candidates against the actual user query. Use embeddings for the first pass and reranking for a second pass, rather than sending the full corpus to `rerank.create()`.

```python
from dashscope import Client

documents = ["Reset a workspace API key", "Configure video output"]
with Client() as client:
    vectors = client.embeddings.create(model="text-embedding-v4", input=documents)
    print([len(item.embedding) for item in vectors.embeddings])

    ranked = client.rerank.create(
        model="gte-rerank-v2", query="How do I rotate a key?",
        documents=documents, top_n=1,
    )
    for item in ranked.results:
        print(documents[item.index], item.relevance_score)
```

Use the same embedding model and vector dimension for indexing and querying. `item.index` refers to the order of the `documents` you sent to rerank, not to a global document ID. For many inputs in a file, see `embeddings.jobs` in the [resource API](../reference/resources.md).

Continue with the [RAG example](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/rag_expert_system.py) for retrieval → rerank → answer generation, or use the [examples hub](../examples.md) for the individual scripts.

## OpenAI-compatible embeddings

Use `client.embeddings.create_openai(model="text-embedding-v4", input=["text to embed"], encoding_format="float")` and read vectors from `result.data`. `AsyncClient` provides the same method with `await`. Native `embeddings.create()` still returns `result.embeddings`; the chat `protocol` setting does not switch it.

The default uses the workspace's `/compatible-mode/v1` root. An explicit `base_url` must be the full compatible service root (for example a proxy's `/v1` or Model Studio's `/compatible-mode/v1`). Encoding and dimension support depend on the model.
