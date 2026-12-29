# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared response boundary for explicitly compatible-mode resources."""

from __future__ import annotations

from typing import TypeVar

import httpx

from dashscope._logging import request_id_from_headers
from dashscope.errors import (
    error_from_business_code,
    error_from_status,
    response_json,
)
from dashscope.types._parse import parse_model
from dashscope.types.common import ResponseBase, with_headers

_Response = TypeVar("_Response", bound=ResponseBase)


def parse_compatible(
    client,
    response: httpx.Response,
    model: type[_Response],
) -> _Response:
    """Keep HTTP and business errors distinct from a successful result."""
    if response.is_success:
        body = response_json(response)
        nested = body.get("error")
        code = body.get("code")
        if not code and not isinstance(nested, dict):
            payload = {**body, "status_code": response.status_code}
            return with_headers(
                parse_model(
                    model,
                    payload,
                    strict=client.config.strict_validation,
                    response=response,
                ),
                response,
            )
        nested = nested if isinstance(nested, dict) else {}
        error = error_from_business_code(
            message=body.get("message")
            or nested.get("message")
            or "Compatible-mode request failed",
            code=code or nested.get("code") or nested.get("type"),
            body=body,
            headers=response.headers,
        )
    else:
        try:
            body = response.json()
        except ValueError:
            body = None
        error = error_from_status(
            response.status_code,
            message=f"HTTP {response.status_code}",
            body=body,
            headers=response.headers,
        )
    if error.request_id is None:
        error.request_id = request_id_from_headers(response.headers)
    if client.raise_on_error:
        raise error
    return with_headers(
        model(
            request_id=error.request_id,
            status_code=response.status_code,
            code=error.code,
            message=error.message,
            is_error=True,
        ),
        response,
    )
