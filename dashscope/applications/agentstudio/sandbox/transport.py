# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared HTTP mechanics for the four Sandbox business facets."""

from __future__ import annotations

import json as json_module
import threading
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx

from dashscope._shared._sdk_ident import get_sdk_headers
from dashscope.errors import (
    APIConnectionError,
    APITimeoutError,
    DashScopeError,
)
from dashscope.transport import AsyncTransport as SDKAsyncTransport
from dashscope.transport import SyncTransport as SDKSyncTransport
from dashscope.transport.http import _dev_mock_requested

from .exceptions import SandboxAPIError
from ._validation import http_url, positive

AGENT = "/api/v1/agentstudio/agent-runtime"
SANDBOX = "/api/v1/agentstudio/sandbox"
FILES = "/api/v1/agentstudio/files"
_MAX_JSON = 8 * 1024 * 1024
_SUFFIXES = (
    AGENT,
    SANDBOX,
    FILES,
    "/api/v1/agentstudio",
    "/compatible-mode/v1",
    "/api/v1",
)


def resolve_base_url(value: str) -> str:
    base = http_url(value)
    # The main SDK's AgentStudio mount appends this suffix;
    # strip it once to keep the proxy base path.
    if base.endswith("/agentstudio"):
        base = base[: -len("/agentstudio")]
    for suffix in _SUFFIXES:
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def _require_live_signed_upload() -> None:
    # Never record a bearer-like upload URL or send a PUT using a replayed
    # ticket. Tests of this workflow can inject an httpx.MockTransport.
    if _dev_mock_requested():
        raise SandboxAPIError(
            "Sandbox signed uploads are unavailable in DevKit mock mode",
            code="MOCK_UNSUPPORTED",
        )


def _key(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 8192
        or any(ord(c) < 33 or ord(c) > 126 or c == "," for c in value)
    ):
        raise ValueError("Invalid API key")
    return value


def _decode(response: httpx.Response, content: bytes) -> Any:
    if response.status_code == 204 or not content:
        return None
    try:
        return json_module.loads(content)
    except (ValueError, UnicodeError):
        if response.is_success:
            raise SandboxAPIError(
                "Invalid JSON response",
                code="INVALID_RESPONSE",
            ) from None
        return None


class _Base:
    def __init__(self, base_url, api_key, timeout, poll_interval):
        self.base_url = resolve_base_url(base_url)
        self.api_key = _key(api_key)
        self.timeout = positive(timeout, "timeout")
        self.poll_interval = positive(poll_interval, "poll_interval")
        self._subscriptions = set()
        self._lock = threading.RLock()
        self._closed = False
        self._closing = False

    def register(self, subscription):
        with self._lock:
            if self._closed or self._closing:
                raise ValueError("Sandbox client is closed")
            self._subscriptions.add(subscription)

    def unregister(self, subscription):
        with self._lock:
            self._subscriptions.discard(subscription)

    def _take_subscriptions(self):
        with self._lock:
            if self._closed or self._closing:
                return None
            # Preview cleanup must still send release requests;
            # close the HTTP pool only after resources are released.
            self._closing = True
            result = tuple(self._subscriptions)
            self._subscriptions.clear()
            return result

    def _prepare(self, path, *, headers=None, timeout=None):
        if self._closed:
            raise ValueError("Sandbox client is closed")
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("A Sandbox API path is required")
        configured = dict(get_sdk_headers(module="agentstudio"))
        configured.update({k.lower(): v for k, v in (headers or {}).items()})
        configured["authorization"] = "Bearer " + self.api_key
        configured.setdefault("accept", "application/json")
        configured.setdefault(
            "x-dashscope-client-request-id",
            str(uuid.uuid4()),
        )
        # The gateway resolves ownership from the host and Bearer token;
        # drop the caller pool's workspace-selection headers.
        # None values are stripped by the SDK 2.0 transport after build
        # (including pool default headers).
        configured["x-dashscope-workspace"] = None
        configured["x-dashscope-workspace-id"] = None
        request_id = configured["x-dashscope-client-request-id"]
        resolved = httpx.Timeout(
            self.timeout if timeout is None else timeout,
        )
        return path, configured, resolved, request_id

    def _transport_error(self, method, request_id, error):
        uncertain = method not in ("GET", "HEAD", "OPTIONS")
        code = "OUTCOME_UNKNOWN" if uncertain else "REQUEST_FAILED"
        if (
            isinstance(error, (APITimeoutError, httpx.TimeoutException))
            and not uncertain
        ):
            code = "REQUEST_TIMEOUT"
        return SandboxAPIError(
            (
                "Request outcome is unknown; query the resource before retrying"
                if uncertain
                else "Sandbox request failed"
            ),
            code=code,
            request_id=request_id,
            outcome_unknown=uncertain,
        )

    def _checked(
        self,
        status_code,
        headers,
        payload,
        agent=False,
        fallback_request_id=None,
    ):
        obj = payload if isinstance(payload, dict) else {}
        error = obj.get("error")
        error = error if isinstance(error, dict) else obj
        business_error = isinstance(obj.get("error"), dict) or (
            obj.get("code") is not None
            and str(obj["code"]) not in ("200", "0", "OK", "SUCCESS")
        )
        request_id = (
            obj.get("request_id")
            or obj.get("requestId")
            or headers.get("x-request-id")
            or headers.get("x-acs-request-id")
            or fallback_request_id
        )
        if not 200 <= status_code < 300 or business_error:
            message = str(
                error.get("message")
                or error.get("errorMsg")
                or f"Platform HTTP {status_code}",
            )
            message = message.replace(self.api_key, "<redacted>")[:8192]
            raise SandboxAPIError(
                message,
                code=str(error.get("code") or "HTTP_ERROR"),
                status_code=status_code,
                request_id=request_id,
            )
        if agent:
            if not isinstance(obj.get("data"), dict):
                raise SandboxAPIError(
                    "Missing Agent response data",
                    code="INVALID_RESPONSE",
                    request_id=request_id,
                )
            return obj["data"]
        return payload

    def _translate(self, exc, method, request_id, agent=False):
        """Rebuild a SandboxAPIError from a core-transport DashScopeError."""
        if isinstance(exc, (APITimeoutError, APIConnectionError)):
            return self._transport_error(method, request_id, exc)
        status_code = getattr(exc, "status_code", None)
        if status_code is not None:
            # DashScopeError keeps the original response headers
            # (passed in by error_from_status),
            # preserving the x-request-id / x-acs-request-id fallback chain.
            self._checked(
                status_code,
                getattr(exc, "headers", None) or {},
                getattr(exc, "body", None),
                agent,
                fallback_request_id=(
                    getattr(exc, "request_id", None) or request_id
                ),
            )
        if getattr(exc, "code", None) == "INVALID_RESPONSE":
            # Core transport capped the error body: preserve the
            # old implementation's semantic shell.
            return SandboxAPIError(
                getattr(exc, "message", None) or str(exc),
                code="INVALID_RESPONSE",
                request_id=request_id,
            )
        return SandboxAPIError(
            str(exc).replace(self.api_key, "<redacted>")[:8192],
            code="REQUEST_FAILED",
            request_id=request_id,
        )

    @staticmethod
    def _signed_request(url, content, headers, timeout):
        try:
            parsed = urlsplit(url)
            _ = parsed.port
        except (ValueError, TypeError):
            raise ValueError("Invalid signed upload URL") from None
        if (
            parsed.scheme not in ("https", "http")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            raise ValueError("Invalid signed upload URL")
        safe = {
            name: value
            for name, value in (headers or {}).items()
            if name.lower()
            not in (
                "authorization",
                "cookie",
                "x-dashscope-workspace",
                "x-dashscope-workspace-id",
            )
        }
        return httpx.Request(
            "PUT",
            url,
            content=content,
            headers=safe,
            extensions={"timeout": httpx.Timeout(timeout).as_dict()},
        )


class Transport(_Base):
    def __init__(
        self,
        base_url,
        api_key,
        timeout=30.0,
        poll_interval=0.35,
        http_client: Optional[httpx.Client] = None,
    ):
        super().__init__(base_url, api_key, timeout, poll_interval)
        # HTTP mechanics come from SDK 2.0; max_retries=0 keeps
        # sandbox's never-auto-retry semantics.
        self._transport = SDKSyncTransport(
            base_url=self.base_url,
            api_key=self.api_key,
            workspace=None,
            user_agent=None,
            timeout=httpx.Timeout(self.timeout),
            max_retries=0,
            http_client=http_client,
        )
        self._client = self._transport.http_client

    def _read(self, response):
        content = bytearray()
        for chunk in response.iter_bytes():
            content.extend(chunk)
            if len(content) > _MAX_JSON:
                raise SandboxAPIError(
                    "Response is too large",
                    code="INVALID_RESPONSE",
                )
        return _decode(response, bytes(content))

    def request(
        self,
        method,
        path,
        *,
        json=None,
        params=None,
        content=None,
        files=None,
        headers=None,
        timeout=None,
        agent=False,
    ):
        path, hdrs, tmo, request_id = self._prepare(
            path,
            headers=headers,
            timeout=timeout,
        )
        try:
            response = self._transport.open_stream(
                method,
                path,
                json=json,
                params=params,
                content=content,
                files=files,
                headers=hdrs,
                timeout=tmo,
                sdk_module="agentstudio",
                max_error_body_bytes=_MAX_JSON,
                follow_redirects=False,
                auth=None,
            )
        except DashScopeError as exc:
            raise self._translate(exc, method, request_id, agent) from None
        try:
            return self._checked(
                response.status_code,
                response.headers,
                self._read(response),
                agent,
            )
        except httpx.TransportError as error:
            raise self._transport_error(method, request_id, error) from None
        finally:
            response.close()

    @contextmanager
    def stream(
        self,
        method,
        path,
        *,
        headers=None,
        timeout=None,
        params=None,
        json=None,
    ):
        path, hdrs, tmo, request_id = self._prepare(
            path,
            headers=headers,
            timeout=timeout,
        )
        try:
            response = self._transport.open_stream(
                method,
                path,
                json=json,
                params=params,
                headers=hdrs,
                timeout=tmo,
                sdk_module="agentstudio",
                max_error_body_bytes=_MAX_JSON,
                follow_redirects=False,
                auth=None,
            )
        except DashScopeError as exc:
            raise self._translate(exc, method, request_id) from None
        try:
            # open_stream only raises for >=400; 3xx must still be handled as failures.
            if not response.is_success:
                self._checked(
                    response.status_code,
                    response.headers,
                    self._read(response),
                )
            yield response
        except httpx.TransportError as error:
            raise self._transport_error(method, request_id, error) from None
        finally:
            response.close()

    def put_signed(self, url, source, *, headers=None, timeout=None):
        _require_live_signed_upload()
        with Path(source).open("rb") as content:
            request = self._signed_request(
                url,
                content,
                headers,
                timeout or self.timeout,
            )
            try:
                response = self._client.send(
                    request,
                    stream=True,
                    auth=None,
                    follow_redirects=False,
                )
                try:
                    if not response.is_success:
                        raise SandboxAPIError(
                            "Signed upload failed",
                            code="SIGNED_UPLOAD_FAILED",
                            status_code=response.status_code,
                        )
                finally:
                    response.close()
            except httpx.TransportError:
                raise SandboxAPIError(
                    "Signed upload outcome is unknown",
                    code="OUTCOME_UNKNOWN",
                    outcome_unknown=True,
                ) from None

    def close(self):
        subscriptions = self._take_subscriptions()
        if subscriptions is None:
            return
        first_error = None
        try:
            for subscription in subscriptions:
                try:
                    subscription.close()
                except Exception as error:
                    if first_error is None:
                        first_error = error
        finally:
            self._closed = True
            # The SDK transport closes only pools it owns; injected pools are left open.
            self._transport.close()
        if first_error is not None:
            raise first_error


class AsyncTransport(_Base):
    def __init__(
        self,
        base_url,
        api_key,
        timeout=30.0,
        poll_interval=0.35,
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        super().__init__(base_url, api_key, timeout, poll_interval)
        # HTTP mechanics come from SDK 2.0; max_retries=0 keeps
        # sandbox's never-auto-retry semantics.
        self._transport = SDKAsyncTransport(
            base_url=self.base_url,
            api_key=self.api_key,
            workspace=None,
            user_agent=None,
            timeout=httpx.Timeout(self.timeout),
            max_retries=0,
            http_client=http_client,
        )
        self._client = self._transport.http_client

    async def _read(self, response):
        content = bytearray()
        async for chunk in response.aiter_bytes():
            content.extend(chunk)
            if len(content) > _MAX_JSON:
                raise SandboxAPIError(
                    "Response is too large",
                    code="INVALID_RESPONSE",
                )
        return _decode(response, bytes(content))

    async def request(
        self,
        method,
        path,
        *,
        json=None,
        params=None,
        content=None,
        files=None,
        headers=None,
        timeout=None,
        agent=False,
    ):
        path, hdrs, tmo, request_id = self._prepare(
            path,
            headers=headers,
            timeout=timeout,
        )
        try:
            response = await self._transport.open_stream(
                method,
                path,
                json=json,
                params=params,
                content=content,
                files=files,
                headers=hdrs,
                timeout=tmo,
                sdk_module="agentstudio",
                max_error_body_bytes=_MAX_JSON,
                follow_redirects=False,
                auth=None,
            )
        except DashScopeError as exc:
            raise self._translate(exc, method, request_id, agent) from None
        try:
            return self._checked(
                response.status_code,
                response.headers,
                await self._read(response),
                agent,
            )
        except httpx.TransportError as error:
            raise self._transport_error(method, request_id, error) from None
        finally:
            await response.aclose()

    @asynccontextmanager
    async def stream(
        self,
        method,
        path,
        *,
        headers=None,
        timeout=None,
        params=None,
        json=None,
    ):
        path, hdrs, tmo, request_id = self._prepare(
            path,
            headers=headers,
            timeout=timeout,
        )
        try:
            response = await self._transport.open_stream(
                method,
                path,
                json=json,
                params=params,
                headers=hdrs,
                timeout=tmo,
                sdk_module="agentstudio",
                max_error_body_bytes=_MAX_JSON,
                follow_redirects=False,
                auth=None,
            )
        except DashScopeError as exc:
            raise self._translate(exc, method, request_id) from None
        try:
            # open_stream only raises for >=400; 3xx must still be handled as failures.
            if not response.is_success:
                self._checked(
                    response.status_code,
                    response.headers,
                    await self._read(response),
                )
            yield response
        except httpx.TransportError as error:
            raise self._transport_error(method, request_id, error) from None
        finally:
            await response.aclose()

    async def put_signed(self, url, source, *, headers=None, timeout=None):
        _require_live_signed_upload()
        with Path(source).open("rb") as content:

            async def chunks():
                while True:
                    chunk = content.read(65536)
                    if not chunk:
                        break
                    yield chunk

            request = self._signed_request(
                url,
                chunks(),
                headers,
                timeout or self.timeout,
            )
            try:
                response = await self._client.send(
                    request,
                    stream=True,
                    auth=None,
                    follow_redirects=False,
                )
                try:
                    if not response.is_success:
                        raise SandboxAPIError(
                            "Signed upload failed",
                            code="SIGNED_UPLOAD_FAILED",
                            status_code=response.status_code,
                        )
                finally:
                    await response.aclose()
            except httpx.TransportError:
                raise SandboxAPIError(
                    "Signed upload outcome is unknown",
                    code="OUTCOME_UNKNOWN",
                    outcome_unknown=True,
                ) from None

    async def aclose(self):
        subscriptions = self._take_subscriptions()
        if subscriptions is None:
            return
        first_error = None
        try:
            for subscription in subscriptions:
                try:
                    await subscription.aclose()
                except Exception as error:
                    if first_error is None:
                        first_error = error
        finally:
            self._closed = True
            # The SDK transport closes only pools it owns; injected pools are left open.
            await self._transport.aclose()
        if first_error is not None:
            raise first_error
