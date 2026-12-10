# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Exercise the offline task notification example without event infrastructure."""

import json
import runpy
from pathlib import Path
from typing import Any, Dict

import pytest

_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples/02_advanced_engineering/async_task_event.py"
)
_EVENT: Dict[str, Any] = {
    "source": "acs.dashscope",
    "type": "dashscope:System:AsyncTaskFinish",
    "data": {
        "task_id": "mock-task",
        "region": "cn-beijing",
        "task_status": "FAILED",
        "contain_result": False,
    },
}


def test_saved_event_prints_only_status(tmp_path, capsys):
    path = tmp_path / "event.json"
    path.write_text(json.dumps(_EVENT), encoding="utf-8")
    runpy.run_path(str(_PATH))["main"](
        [str(path), "--task-id", "mock-task", "--region", "cn-beijing"],
    )
    assert capsys.readouterr().out == "FAILED\n"


@pytest.mark.parametrize(
    "changed",
    [
        {"source": "other"},
        {"type": "dashscope:Other"},
        {"data": []},
        {"data": {**_EVENT["data"], "task_id": "other-task"}},
        {"data": {**_EVENT["data"], "region": "ap-southeast-1"}},
        {"data": {**_EVENT["data"], "task_status": "PENDING"}},
        {"data": {**_EVENT["data"], "task_status": []}},
    ],
)
def test_unmatched_or_malformed_event_is_rejected(changed):
    parse = runpy.run_path(str(_PATH))["task_status"]
    with pytest.raises(ValueError):
        parse(
            {**_EVENT, **changed},
            expected_task_id="mock-task",
            expected_region="cn-beijing",
        )
