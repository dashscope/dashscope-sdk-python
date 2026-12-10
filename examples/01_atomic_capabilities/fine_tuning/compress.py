# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 model-compression example: list quantization
templates, and (optionally) the compress-job lifecycle.

Compression is quantization-only and currently Beijing-region only;
the base model must be a full-parameter fine-tune (LoRA / already
quantized models are not supported). The produced quantized_output
model name feeds deployments.

The read-only template listing runs as-is. The job-creation section
is commented out: uncomment it after setting DASHSCOPE_COMPRESS_MODEL
to one of your full-parameter fine-tunes.
"""

import os

import dashscope

# Authentication: the client reads the API key from the
# DASHSCOPE_API_KEY environment variable by default; you can also
# pass it explicitly via dashscope.Client(api_key="sk-xxx").
COMPRESS_MODEL = os.environ.get("DASHSCOPE_COMPRESS_MODEL", "")


if __name__ == "__main__":
    client = dashscope.Client()

    # List the quantization catalog: every quantizable custom model
    # with its templates and supported base_models (not paginated)
    print("----- list compress templates -----")
    catalog = client.fine_tunes.compress.templates.list()
    for template in catalog.templates:
        print(f"template_id={template.template_id}")

    # List compression jobs (paged)
    print("----- list compress jobs -----")
    page = client.fine_tunes.compress.jobs.list(page_no=1, page_size=10)
    for job in page.items:
        print(f"task_id={job.task_id}, status={job.status}")

    # Full lifecycle: create -> wait -> (deploy the quantized output).
    # Uncomment after setting DASHSCOPE_COMPRESS_MODEL and picking a
    # template_id from the catalog above.
    #
    # print("----- create compress job -----")
    # job = client.fine_tunes.compress.jobs.create(
    #     model=COMPRESS_MODEL,
    #     template_id="<template_id from the catalog>",
    # )
    #
    # print("----- wait for completion -----")
    # job = client.fine_tunes.compress.jobs.wait(job)
    # print(f"status={job.status}, output={job.quantized_output}")
    #
    # # Job logs / cancel / delete mirror the fine-tunes parent:
    # # client.fine_tunes.compress.jobs.logs(job.task_id)
    # # client.fine_tunes.compress.jobs.cancel(job.task_id)
    # # client.fine_tunes.compress.jobs.delete(job.task_id)


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   jobs.create is a billed write: it pins max_retries=0 by default
#   (no idempotency key on the wire). Deploy the quantized_output via
#   client.deployments afterwards.
# -------------------------------------------------------------
