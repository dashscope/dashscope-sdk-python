# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""SSE framing shared by the job-event streams (fine-tunes, deployments).

Like 1.x ``StreamEventMixin``, each ``data:`` line is delivered immediately.
The exact ``error`` event (with or without the optional space after the
colon) ends the stream. A blank line clears the event and optional
``status:`` for the next frame.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Iterator, Mapping, Optional, Tuple

from dashscope._logging import (
    get_logger,
    request_id_for_log,
    request_id_from_headers,
)
from dashscope.errors import (
    DashScopeError,
    error_from_business_code,
    error_from_status,
)

__all__ = []


def _try_json(data: str) -> Any:
    try:
        return json.loads(data)
    except (TypeError, ValueError):
        return data


def _log_stream_error(
    data: str,
    headers: Optional[Mapping[str, str]],
) -> None:
    if headers is None:
        return
    body = _try_json(data)
    body = body if isinstance(body, dict) else {}
    code = body.get("code")
    get_logger("transport.sse").error(
        "SSE business error: code=%s, request_id=%s",
        code if isinstance(code, str) else "unknown",
        request_id_for_log(
            body.get("request_id"),
            request_id_from_headers(headers),
        ),
    )


def _stream_error(
    status_code: Optional[int],
    data: str,
    headers: Optional[Mapping[str, str]] = None,
) -> DashScopeError:
    """Build the error for one ``event:error`` frame.

    ``status:`` is optional on the wire. Absent, the frame is a business
    failure carried on an HTTP 200 stream -- not a server 500 that nothing
    reported -- so the body's own ``code`` picks the class.
    """
    body = _try_json(data)
    message = data
    if isinstance(body, dict):
        message = body.get("message") or data
    if status_code is None:
        error = error_from_business_code(message=message, body=body)
    else:
        error = error_from_status(status_code, message=message, body=body)
    # Preserve the historical body-only ID contract on job-event exceptions.
    _log_stream_error(data, headers)
    return error


_JobEvent = Tuple[bool, Optional[int], str]


class _JobEventDecoder:
    """Dispatch each job data line immediately, without reading ahead."""

    def __init__(self) -> None:
        self.is_error = False
        self.status_code: Optional[int] = None

    def feed(self, line: str) -> Optional[_JobEvent]:
        if not line:
            self.is_error = False
            self.status_code = None
            return None

        field, sep, value = line.partition(":")
        if field == "event":
            # SSE permits one optional space after the colon.
            self.is_error = value in ("error", " error")
        elif field == "status" and sep:
            self.status_code = int(value.strip())
        elif field == "data" and sep:
            return self.is_error, self.status_code, value.strip()
        return None


def _iter_sse(response) -> Iterator[_JobEvent]:
    decoder = _JobEventDecoder()
    try:
        for line in response.iter_lines():
            event = decoder.feed(line)
            if event is not None:
                yield event
                if decoder.is_error:
                    break
    except Exception:
        get_logger("transport.sse").error(
            "Failed to read or parse job SSE stream, request_id=%s",
            request_id_for_log(request_id_from_headers(response.headers)),
        )
        raise


async def _aiter_sse(response) -> AsyncIterator[_JobEvent]:
    decoder = _JobEventDecoder()
    try:
        async for line in response.aiter_lines():
            event = decoder.feed(line)
            if event is not None:
                yield event
                if decoder.is_error:
                    break
    except Exception:
        get_logger("transport.sse").error(
            "Failed to read or parse job SSE stream, request_id=%s",
            request_id_for_log(request_id_from_headers(response.headers)),
        )
        raise
