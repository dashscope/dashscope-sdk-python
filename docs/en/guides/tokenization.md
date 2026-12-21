---
description: "Choose server-side token counting or local Qwen tokenization for a context budget."
---
# Tokenization

Use `client.tokenization.count()` when you want the service to count input for a model. Pass `prompt=` for plain text or `messages=` for a chat history. Count the messages you actually plan to send and leave room for output.

??? example "Full example: tokenization.py"
    ```python
    --8<-- "examples/01_atomic_capabilities/text_generation/tokenization.py"
    ```

## Estimate a budget locally

Use the local Qwen tokenizer to trim candidate context without making a service request for each segment:

```python
from dashscope import get_tokenizer

tokenizer = get_tokenizer("qwen-plus")
print(len(tokenizer.encode("How large is this piece of context?")))
```

The first use can download the vocabulary. To run offline, provision a compatible vocab file ahead of time and set `DASHSCOPE_QWEN_VOCAB` to its path. A local text count is not a substitute for counting a fully formatted request on the service or reading actual `usage` after inference.

See the [resource API](../reference/resources.md) and [RAG examples](../examples.md) for counting and pruning in a larger flow.
