# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Query any saved async task ID through the unified read-only jobs API.

You do not need to know which native resource submitted the task.
Set DASHSCOPE_API_KEY, and DASHSCOPE_REGION / DASHSCOPE_WORKSPACE to
the same values used at submission. Submit or cancel through the
original resource's ``.jobs``; this sample only reads.
"""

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
    parser.add_argument(
        "--task-id",
        required=True,
        type=_task_id,
        help="task ID saved at submission time",
    )
    parser.add_argument(
        "--status",
        default="RUNNING",
        help="status filter for the catalog page (default: RUNNING)",
    )
    parser.add_argument("--page-size", type=int, default=10)
    parser.add_argument(
        "--wait",
        action="store_true",
        help="poll with backoff until the task finishes",
    )
    parser.add_argument("--wait-timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    with Client() as client:
        snapshot = client.jobs.fetch(args.task_id)
        print(f"task {snapshot.task_id}: {snapshot.status}")
        page = client.jobs.list(status=args.status, page_size=args.page_size)
        print(f"{args.status} tasks: {page.total_count}")
        for task in page.tasks:
            print(f"  {task.task_id}: {task.status}")
        if args.wait and not snapshot.finished and not snapshot.is_error:
            snapshot = client.jobs.wait(snapshot, timeout=args.wait_timeout)
            print(f"final: {snapshot.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
