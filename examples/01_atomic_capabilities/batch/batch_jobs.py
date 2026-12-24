# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""dashscope 2.0 Batch example: list batch files/jobs, and (optionally)
the full upload -> create -> wait -> download lifecycle.

The read-only list sections run as-is. The creation section is
commented out: uncomment it after preparing a requests JSONL file
(each line: {"custom_id": ..., "method": "POST", "url":
"/v1/chat/completions", "body": {...}}).
"""

import os

import dashscope

# Authentication: the client reads the API key from the
# DASHSCOPE_API_KEY environment variable by default; you can also
# pass it explicitly via dashscope.Client(api_key="sk-xxx").
INPUT_FILE = os.environ.get("DASHSCOPE_BATCH_INPUT_FILE", "requests.jsonl")


if __name__ == "__main__":
    client = dashscope.Client()

    # List uploaded batch files (compatible-mode store, cursor-paged;
    # distinct from the native client.files used for fine-tuning)
    print("----- list batch files -----")
    files = client.batches.files.list(purpose="batch")
    for file in files.items:
        print(f"file_id={file.file_id}, filename={file.filename}")

    # List batch jobs (cursor-paged)
    print("----- list batches -----")
    page = client.batches.list(limit=10)
    for batch in page.items:
        print(f"batch_id={batch.batch_id}, status={batch.status}")

    # Full lifecycle: validate -> upload -> create -> wait -> download.
    # Uncomment after preparing INPUT_FILE. An uploaded input file id is
    # reusable across creates -- no re-upload needed.
    #
    # print("----- validate input (local, no network) -----")
    # rows = client.batches.validate_input(
    #     INPUT_FILE, endpoint="/v1/chat/completions"
    # )
    # print(f"validated rows: {rows}")
    #
    # print("----- upload input file -----")
    # file = client.batches.files.upload(file_path=INPUT_FILE)
    #
    # print("----- create batch -----")
    # batch = client.batches.create(
    #     input_file_id=file.file_id,
    #     endpoint="/v1/chat/completions",
    #     completion_window="24h",
    # )
    #
    # print("----- wait for completion -----")
    # batch = client.batches.wait(batch)
    # print(f"status={batch.status}, counts={batch.request_counts}")
    #
    # print("----- download results -----")
    # output = client.batches.download_output(batch)
    # if output is not None:
    #     output.write_to_file("output.jsonl")
    # errors = client.batches.download_error(batch)
    # if errors is not None:
    #     errors.write_to_file("errors.jsonl")


# --- Production springboard (Best Practices & Patterns) -------
# Minimal runnable atomic call above; to productionize it, see:
#   Offline mock debugging: 02_advanced_engineering/local_mock_debugging.py
#   Backoff + breaker DR: 02_advanced_engineering/circuit_breaker_retry.py
#   batches.create is a billed write: it pins max_retries=0 by default
#   (no idempotency key on the wire); reuse input file ids across runs.
# -------------------------------------------------------------
