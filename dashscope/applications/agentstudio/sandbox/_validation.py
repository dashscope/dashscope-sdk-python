# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Validation at public input and protocol boundaries."""

from __future__ import annotations

import math
import time
from datetime import timedelta
from numbers import Real
from typing import BinaryIO, Iterator, Optional
from urllib.parse import quote, urlsplit, urlunsplit

from .exceptions import SandboxWaitTimeoutError


def required(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def resource_id(value: str) -> str:
    required(value, "resource_id")
    if (
        len(value) > 256
        or value in (".", "..")
        or any(ord(c) < 33 or ord(c) == 127 or c in "/\\?#%" for c in value)
    ):
        raise ValueError("Invalid resource ID")
    return quote(value, safe="-._~")


def positive(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive duration")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive duration")
    return result


def seconds(
    value: Real,
    name: str,
    minimum: int = 1,
    maximum: Optional[int] = None,
) -> int:
    if isinstance(value, timedelta):
        value = value.total_seconds()
    result = positive(value, name)
    if not result.is_integer() or result < minimum:
        raise ValueError(f"{name} must be whole seconds >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} exceeds the maximum {maximum}")
    return int(result)


def deadline(wait: Real) -> float:
    return time.monotonic() + positive(wait, "timeout")


def remaining(end: float, identifier: str, status: str) -> float:
    result = end - time.monotonic()
    if result <= 0:
        raise SandboxWaitTimeoutError(identifier, status)
    return result


def filename(value: str) -> str:
    required(value, "filename")
    if (
        value in (".", "..")
        or "/" in value
        or "\\" in value
        or any(ord(c) < 32 or ord(c) == 127 for c in value)
    ):
        raise ValueError(
            "filename must be a file name without path components",
        )
    return value


def http_url(value: str, name: str = "base_url") -> str:
    required(value, name)
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError(f"{name} must be a valid HTTP(S) URL") from None
    # Keep URL credential, host and control-character checks together.
    if (
        # pylint: disable-next=too-many-boolean-expressions
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(ord(c) < 33 or ord(c) == 127 for c in value)
        or port == 0
    ):
        raise ValueError(
            f"{name} must be an HTTP(S) URL without credentials or query",
        )
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""),
    )


def bounded_stream(
    stream: BinaryIO,
    limit: int,
    size: int = -1,
) -> Iterator[bytes]:
    """Upload in chunks and close the supplied content on every exit path."""
    count = 0
    try:
        if isinstance(size, bool) or size < -1:
            raise ValueError("size_bytes must be nonnegative or -1")
        if size > limit:
            raise ValueError("File exceeds the instance upload limit")
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if not isinstance(chunk, bytes):
                raise ValueError("Upload content must be a binary stream")
            count += len(chunk)
            if count > limit or (0 <= size < count):
                raise ValueError("File exceeds the instance upload limit")
            yield chunk
        if size >= 0 and count != size:
            raise ValueError("Upload size does not match the supplied content")
    finally:
        stream.close()
