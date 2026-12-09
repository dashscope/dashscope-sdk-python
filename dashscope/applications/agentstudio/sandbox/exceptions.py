# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Sandbox protocol errors; compatible with the main SDK error family."""

from typing import Any, Optional

from dashscope.errors import DashScopeError


class SandboxAPIError(DashScopeError):
    """A platform error, including an unconfirmed mutating request."""

    def __init__(
        self,
        message: str,
        *,
        code: Optional[str] = None,
        status_code: Optional[int] = None,
        request_id: Optional[str] = None,
        body: Any = None,
        outcome_unknown: bool = False,
    ) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            request_id=request_id,
            body=body,
        )
        self.outcome_unknown = outcome_unknown


class SandboxWaitTimeoutError(SandboxAPIError, TimeoutError):
    """Waiting ended; the resource ID remains usable for a later query."""

    def __init__(self, resource_id: str, status: str) -> None:
        super().__init__(
            "Sandbox resource wait timed out",
            code="WAIT_TIMEOUT",
        )
        self.resource_id = resource_id
        self.status = status
