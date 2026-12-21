# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Ordinary Sandbox operations and resource handles."""

from typing import List, Optional

from .exceptions import SandboxAPIError
from .models import (
    ConnectionOptions,
    OfficialImage,
    SandboxConnection,
    SandboxCreateRequest,
    SandboxInfo,
)
from .transport import SANDBOX, AsyncTransport, Transport
from ._validation import required, resource_id, seconds


def _path(sandbox_id: str) -> str:
    return SANDBOX + "/sandboxes/" + resource_id(sandbox_id)


def _query(template_id, sandbox_id, state, limit) -> dict:
    params = {"limit": seconds(limit, "limit")}
    for name, value in (
        ("templateID", template_id),
        ("sandboxID", sandbox_id),
        ("state", state),
    ):
        if value is not None:
            params[name] = required(value, name)
    return params


def _list(data) -> List[SandboxInfo]:
    if not isinstance(data, list):
        raise SandboxAPIError(
            "Sandbox list must be an array",
            code="INVALID_RESPONSE",
        )
    return [SandboxInfo.from_dict(item) for item in data]


class SandboxesClient:
    def __init__(self, transport: Transport):
        self._http = transport

    def create(self, request: SandboxCreateRequest) -> "SandboxHandle":
        return SandboxHandle(
            self,
            SandboxInfo.from_dict(
                self._http.request(
                    "POST",
                    SANDBOX + "/sandboxes",
                    json=request.to_dict(),
                ),
            ),
        )

    def list(
        self,
        template_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> List[SandboxInfo]:
        return _list(
            self._http.request(
                "GET",
                SANDBOX + "/v2/sandboxes",
                params=_query(template_id, sandbox_id, state, limit),
            ),
        )

    def get(self, sandbox_id: str) -> SandboxInfo:
        return SandboxInfo.from_dict(
            self._http.request("GET", _path(sandbox_id)),
        )

    def connect(
        self,
        sandbox_id: str,
        options: Optional[ConnectionOptions] = None,
    ) -> "SandboxHandle":
        return SandboxHandle(
            self,
            SandboxInfo.from_dict(
                self._http.request(
                    "POST",
                    _path(sandbox_id) + "/connect",
                    json=options.to_dict() if options is not None else {},
                ),
            ),
        )

    def pause(self, sandbox_id: str) -> None:
        self._http.request("POST", _path(sandbox_id) + "/pause", json={})

    def resume(
        self,
        sandbox_id: str,
        options: Optional[ConnectionOptions] = None,
    ) -> "SandboxHandle":
        return SandboxHandle(
            self,
            SandboxInfo.from_dict(
                self._http.request(
                    "POST",
                    _path(sandbox_id) + "/resume",
                    json=options.to_dict() if options is not None else {},
                ),
            ),
        )

    def release(self, sandbox_id: str) -> None:
        self._http.request("DELETE", _path(sandbox_id))

    def open_web_ui(self, image: OfficialImage, options=None):
        from .web_ui import open_web_ui

        return open_web_ui(self, self._http, image, options)


class SandboxHandle:
    """A handle holds connection details; release is always explicit."""

    def __init__(self, client: SandboxesClient, info: SandboxInfo):
        self._client = client
        self._id = info.id
        self._template_id = info.template_id
        self._connection = info.connection

    @property
    def id(self) -> str:
        return self._id

    @property
    def sandbox_id(self) -> str:
        return self._id

    @property
    def template_id(self) -> Optional[str]:
        return self._template_id

    @property
    def connection(self) -> Optional[SandboxConnection]:
        return self._connection

    def get(self) -> SandboxInfo:
        info = self._client.get(self.id)
        self._connection = info.connection
        return info

    def connect(
        self,
        options: Optional[ConnectionOptions] = None,
    ) -> "SandboxHandle":
        self._connection = self._client.connect(self.id, options).connection
        return self

    def pause(self) -> None:
        self._client.pause(self.id)

    def resume(
        self,
        options: Optional[ConnectionOptions] = None,
    ) -> "SandboxHandle":
        self._connection = self._client.resume(self.id, options).connection
        return self

    def release(self) -> None:
        self._client.release(self.id)

    def __repr__(self) -> str:
        return f"SandboxHandle(id={self.id!r})"


class AsyncSandboxesClient:
    def __init__(self, transport: AsyncTransport):
        self._http = transport

    async def create(
        self,
        request: SandboxCreateRequest,
    ) -> "AsyncSandboxHandle":
        return AsyncSandboxHandle(
            self,
            SandboxInfo.from_dict(
                await self._http.request(
                    "POST",
                    SANDBOX + "/sandboxes",
                    json=request.to_dict(),
                ),
            ),
        )

    async def list(
        self,
        template_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> List[SandboxInfo]:
        return _list(
            await self._http.request(
                "GET",
                SANDBOX + "/v2/sandboxes",
                params=_query(template_id, sandbox_id, state, limit),
            ),
        )

    async def get(self, sandbox_id: str) -> SandboxInfo:
        return SandboxInfo.from_dict(
            await self._http.request("GET", _path(sandbox_id)),
        )

    async def connect(
        self,
        sandbox_id: str,
        options: Optional[ConnectionOptions] = None,
    ) -> "AsyncSandboxHandle":
        return AsyncSandboxHandle(
            self,
            SandboxInfo.from_dict(
                await self._http.request(
                    "POST",
                    _path(sandbox_id) + "/connect",
                    json=options.to_dict() if options is not None else {},
                ),
            ),
        )

    async def pause(self, sandbox_id: str) -> None:
        await self._http.request("POST", _path(sandbox_id) + "/pause", json={})

    async def resume(
        self,
        sandbox_id: str,
        options: Optional[ConnectionOptions] = None,
    ) -> "AsyncSandboxHandle":
        return AsyncSandboxHandle(
            self,
            SandboxInfo.from_dict(
                await self._http.request(
                    "POST",
                    _path(sandbox_id) + "/resume",
                    json=options.to_dict() if options is not None else {},
                ),
            ),
        )

    async def release(self, sandbox_id: str) -> None:
        await self._http.request("DELETE", _path(sandbox_id))

    async def open_web_ui(self, image: OfficialImage, options=None):
        from .web_ui import async_open_web_ui

        return await async_open_web_ui(self, self._http, image, options)


class AsyncSandboxHandle:
    def __init__(self, client: AsyncSandboxesClient, info: SandboxInfo):
        self._client = client
        self._id = info.id
        self._template_id = info.template_id
        self._connection = info.connection

    @property
    def id(self) -> str:
        return self._id

    @property
    def sandbox_id(self) -> str:
        return self._id

    @property
    def template_id(self) -> Optional[str]:
        return self._template_id

    @property
    def connection(self) -> Optional[SandboxConnection]:
        return self._connection

    async def get(self) -> SandboxInfo:
        info = await self._client.get(self.id)
        self._connection = info.connection
        return info

    async def connect(
        self,
        options: Optional[ConnectionOptions] = None,
    ) -> "AsyncSandboxHandle":
        self._connection = (
            await self._client.connect(self.id, options)
        ).connection
        return self

    async def pause(self) -> None:
        await self._client.pause(self.id)

    async def resume(
        self,
        options: Optional[ConnectionOptions] = None,
    ) -> "AsyncSandboxHandle":
        self._connection = (
            await self._client.resume(self.id, options)
        ).connection
        return self

    async def release(self) -> None:
        await self._client.release(self.id)

    def __repr__(self) -> str:
        return f"AsyncSandboxHandle(id={self.id!r})"
