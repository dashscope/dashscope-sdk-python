# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Inspect a saved DashScope task-finish event; does not call any API."""

import argparse
import json
from pathlib import Path

_TERMINAL_STATUSES = {"SUCCEEDED", "FAILED", "CANCELED", "UNKNOWN"}


def task_status(event, *, expected_task_id, expected_region):
    """Match an event against a task already known to the application.

    The source and type are routing metadata, not proof of authenticity.
    Authenticate delivery and get the ID and region from trusted records.
    """
    if not isinstance(event, dict) or (
        event.get("source") != "acs.dashscope"
        or event.get("type") != "dashscope:System:AsyncTaskFinish"
    ):
        raise ValueError("not a DashScope task-finish event")
    data = event.get("data")
    if not isinstance(data, dict) or (
        data.get("task_id") != expected_task_id
        or data.get("region") != expected_region
    ):
        raise ValueError("event does not match the stored task and region")
    status = data.get("task_status")
    if not isinstance(status, str) or status not in _TERMINAL_STATUSES:
        raise ValueError("invalid task-finish status")
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_file", type=Path)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--region", required=True)
    args = parser.parse_args(argv)
    try:
        event = json.loads(args.event_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        parser.error("could not read event JSON")
    try:
        status = task_status(
            event,
            expected_task_id=args.task_id,
            expected_region=args.region,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(status)


if __name__ == "__main__":
    main()
