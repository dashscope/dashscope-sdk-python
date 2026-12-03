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
    # 主 SDK 的 AgentStudio 挂载会追加此后缀；仅去掉一次，保留代理基础路径。
    if base.endswith("/agentstudio"):
        base = base[: -len("/agentstudio")]
    for suffix in _SUFFIXES:
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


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
            # 预览清理仍需发出释放请求，资源关闭完成后再关闭HTTP池。
            self._closing = True
            result = tuple(self._subscriptions)
            self._subscriptions.clear()
            return result

    def _request(self, method, path, *, headers=None, timeout=None, **kwargs):
        if self._closed:
            raise ValueError("Sandbox client is closed")
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("A Sandbox API path is required")
        configured = dict(get_sdk_headers(module="agentstudio"))
        configured.update(headers or {})
        configured["Authorization"] = "Bearer " + self.api_key
        configured.setdefault("Accept", "application/json")
        configured.setdefault(
            "x-dashscope-client-request-id",
            str(uuid.uuid4()),
        )
        request = self._client.build_request(
            method,
            self.base_url + path,
            headers=configured,
            timeout=self.timeout if timeout is None else timeout,
            **kwargs,
        )
        # 资源归属由网关根据域名和Bearer解析；不带调用方HTTP池的空间选择头。
        for name in ("X-DashScope-WorkSpace", "X-DashScope-Workspace-Id"):
            request.headers.pop(name, None)
        return request

    def _transport_error(self, request, error):
        uncertain = request.method not in ("GET", "HEAD", "OPTIONS")
        code = "OUTCOME_UNKNOWN" if uncertain else "REQUEST_FAILED"
        if isinstance(error, httpx.TimeoutException) and not uncertain:
            code = "REQUEST_TIMEOUT"
        return SandboxAPIError(
            (
                "Request outcome is unknown; query the resource before retrying"
                if uncertain
                else "Sandbox request failed"
            ),
            code=code,
            request_id=request.headers.get("x-dashscope-client-request-id"),
            outcome_unknown=uncertain,
        )

    def _checked(self, response, payload, agent=False):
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
            or response.headers.get("x-request-id")
            or response.headers.get("x-acs-request-id")
        )
        if not response.is_success or business_error:
            message = str(
                error.get("message")
                or error.get("errorMsg")
                or f"Platform HTTP {response.status_code}",
            )
            message = message.replace(self.api_key, "<redacted>")[:8192]
            raise SandboxAPIError(
                message,
                code=str(error.get("code") or "HTTP_ERROR"),
                status_code=response.status_code,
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
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=self.timeout,
            follow_redirects=False,
        )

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
        request = self._request(
            method,
            path,
            json=json,
            params=params,
            content=content,
            files=files,
            headers=headers,
            timeout=timeout,
        )
        try:
            response = self._client.send(
                request,
                stream=True,
                follow_redirects=False,
                auth=None,
            )
            try:
                return self._checked(response, self._read(response), agent)
            finally:
                response.close()
        except httpx.TransportError as error:
            raise self._transport_error(request, error) from None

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
        request = self._request(
            method,
            path,
            headers=headers,
            timeout=timeout,
            params=params,
            json=json,
        )
        try:
            response = self._client.send(
                request,
                stream=True,
                follow_redirects=False,
                auth=None,
            )
            try:
                if not response.is_success:
                    self._checked(response, self._read(response))
                yield response
            finally:
                response.close()
        except httpx.TransportError as error:
            raise self._transport_error(request, error) from None

    def put_signed(self, url, source, *, headers=None, timeout=None):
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
            if self._owns_client:
                self._client.close()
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
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=False,
        )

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
        request = self._request(
            method,
            path,
            json=json,
            params=params,
            content=content,
            files=files,
            headers=headers,
            timeout=timeout,
        )
        try:
            response = await self._client.send(
                request,
                stream=True,
                follow_redirects=False,
                auth=None,
            )
            try:
                return self._checked(
                    response,
                    await self._read(response),
                    agent,
                )
            finally:
                await response.aclose()
        except httpx.TransportError as error:
            raise self._transport_error(request, error) from None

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
        request = self._request(
            method,
            path,
            headers=headers,
            timeout=timeout,
            params=params,
            json=json,
        )
        try:
            response = await self._client.send(
                request,
                stream=True,
                follow_redirects=False,
                auth=None,
            )
            try:
                if not response.is_success:
                    self._checked(response, await self._read(response))
                yield response
            finally:
                await response.aclose()
        except httpx.TransportError as error:
            raise self._transport_error(request, error) from None

    async def put_signed(self, url, source, *, headers=None, timeout=None):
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
            if self._owns_client:
                await self._client.aclose()
        if first_error is not None:
            raise first_error
