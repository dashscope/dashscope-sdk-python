# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""List and cancel recorded-file transcription tasks (no new submission)."""

import argparse

from dashscope import Client


def _task_id(value):
    if not value or any(char.isspace() or char in "/\\?#" for char in value):
        raise argparse.ArgumentTypeError(
            "task ID must be a nonempty ID, not a URL",
        )
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--list",
        action="store_true",
        dest="list_tasks",
        help="page through transcription tasks (default action)",
    )
    action.add_argument(
        "--cancel",
        type=_task_id,
        metavar="TASK_ID",
        help="cancel a PENDING task when the model supports cancellation",
    )
    parser.add_argument(
        "--model",
        default="paraformer-v2",
        help="model_name filter for --list; without it the page can "
        "include other task types",
    )
    parser.add_argument("--status", help="optional task status filter")
    parser.add_argument("--page-no", type=int, default=1)
    parser.add_argument("--page-size", type=int, default=10)
    args = parser.parse_args(argv)

    # Set DASHSCOPE_API_KEY, and DASHSCOPE_REGION / DASHSCOPE_WORKSPACE
    # to the same values used when the task was submitted.
    with Client() as client:
        if args.cancel:
            job = client.audio.asr.jobs.cancel(args.cancel, max_retries=0)
            print(f"task {job.task_id}: {job.status}")
            return 1 if job.is_error else 0
        page = client.audio.asr.jobs.list(
            model_name=args.model,
            status=args.status,
            page_no=args.page_no,
            page_size=args.page_size,
        )
        print(f"total: {page.total_count}")
        for task in page.tasks:
            print(f"{task.task_id}: {task.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())