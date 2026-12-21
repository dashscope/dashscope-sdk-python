---
description: "准备 Python SDK 开发环境，运行格式检查与测试，预览中英文文档。"
---
# 开发者指南

## 准备仓库

在仓库根目录创建虚拟环境，安装项目与测试依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements-test.txt
pre-commit install
```

## 格式化与测试

格式化和检查以 [pre-commit 配置](https://github.com/dashscope/dashscope-sdk-python/blob/main/.pre-commit-config.yaml)为准，包括 Black、flake8 和 pylint。可分别运行主线、归档兼容或完整套件：

```bash
pre-commit run --all-files
python -m pytest tests --ignore=tests/legacy_1x -q
python -m pytest tests/legacy_1x -q
python -m pytest tests -q
```

全量测试包含 Qwen 分词测试。离线环境请在运行 pytest 前预置词表，并将 `DASHSCOPE_QWEN_VOCAB` 指向该文件，见[分词器指南](guides/tokenization.md)。

要快速验证 SDK 用法，可从[示例中心](examples.md)的离线 Mock 开始。

## 预览文档

```bash
python -m pip install -r requirements-doc.txt
python tools/gen_reference.py --check
python -m mkdocs build --strict
python -m mkdocs serve
```

同时更新中英文。公共符号改变时，用 `python tools/gen_reference.py` 更新 API 列表并检查差异。参阅[维护指南](https://github.com/dashscope/dashscope-sdk-python/blob/main/docs/README_zh.md)和[两站统一模板](https://github.com/dashscope/dashscope-sdk-python/blob/main/DOCS_TEMPLATE.md)。
