# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Managed Harness Agent instances, sessions, turns, and operations."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, BinaryIO, Optional, Sequence, Union

from .exceptions import SandboxAPIError, SandboxWaitTimeoutError
from .models import (
    AgentInstanceInfo,
    AgentOperationInfo,
    AgentPage,
    AgentSessionInfo,
    AgentTemplateConfig,
    AgentTurnInfo,
    LaunchRequest,
    TurnResult,
    UploadedFile,
)
from .streaming import AsyncEventSubscription, EventSubscription
from .transport import AGENT, AsyncTransport, Transport
from ._validation import (
    bounded_stream,
    deadline,
    filename,
    remaining,
    required,
    resource_id,
    seconds,
)

_DEFAULT_UPLOAD_LIMIT = 16 * 1024 * 1024
_OPERATION_TERMINAL = frozenset(("SUCCEEDED", "FAILED", "UNKNOWN"))
_TURN_TERMINAL = _OPERATION_TERMINAL | {"CANCELLED"}


def _page_params(limit: int, cursor: Optional[str]) -> dict:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 100
    ):
        raise ValueError("limit must be between 1 and 100")
    params: dict[str, Any] = {"limit": limit}
    if cursor is not None:
        params["cursor"] = required(cursor, "cursor")
    return params


def _response_id(data: dict, name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str) or not value.strip():
        raise SandboxAPIError(
            "Missing response identifier",
            code="INVALID_RESPONSE",
        )
    resource_id(value)
    return value


def _operation_result(info: AgentOperationInfo) -> AgentOperationInfo:
    if info.status in ("FAILED", "UNKNOWN"):
        error = info.error
        code = error.get("code") if isinstance(error, dict) else None
        failure = SandboxAPIError(
            f"Operation {info.id} ended with {info.status}",
            code=code or "OPERATION_" + info.status,
            outcome_unknown=info.status == "UNKNOWN",
        )
        failure.resource_id = info.id
        failure.status = info.status
        raise failure
    return info


def _wait(
    transport: Transport,
    path: str,
    identifier: str,
    timeout: float,
    terminal: frozenset,
) -> dict:
    end = deadline(timeout)
    status = "UNKNOWN"
    while True:
        budget = remaining(end, identifier, status)
        try:
            data = transport.request(
                "GET",
                path,
                agent=True,
                timeout=min(transport.timeout, budget),
            )
        except SandboxAPIError as error:
            if error.code == "REQUEST_TIMEOUT" and budget <= transport.timeout:
                raise SandboxWaitTimeoutError(identifier, status) from error
            raise
        status = required(data.get("status"), "response status")
        remaining(end, identifier, status)
        if status in terminal:
            return data
        time.sleep(
            min(transport.poll_interval, remaining(end, identifier, status)),
        )


async def _await(
    transport: AsyncTransport,
    path: str,
    identifier: str,
    timeout: float,
    terminal: frozenset,
) -> dict:
    end = deadline(timeout)
    status = "UNKNOWN"
    while True:
        budget = remaining(end, identifier, status)
        try:
            data = await transport.request(
                "GET",
                path,
                agent=True,
                timeout=min(transport.timeout, budget),
            )
        except SandboxAPIError as error:
            if error.code == "REQUEST_TIMEOUT" and budget <= transport.timeout:
                raise SandboxWaitTimeoutError(identifier, status) from error
            raise
        status = required(data.get("status"), "response status")
        remaining(end, identifier, status)
        if status in terminal:
            return data
        await asyncio.sleep(
            min(transport.poll_interval, remaining(end, identifier, status)),
        )


def _prompt(
    text: str,
    files: Sequence[UploadedFile],
    deadline_seconds: int,
    instance_id: Optional[str],
) -> dict:
    required(text, "text")
    if len(text.encode("utf-8")) > 1024 * 1024:
        raise ValueError("text must contain at most 1048576 UTF-8 bytes")
    duration = seconds(deadline_seconds, "deadline_seconds", maximum=3600)
    if len(files) > 16:
        raise ValueError("A prompt can reference at most 16 files")
    identifiers = []
    owner = instance_id
    for file in files:
        if not isinstance(file, UploadedFile):
            raise ValueError("files must contain uploaded file references")
        resource_id(file.id)
        if file.id in identifiers:
            raise ValueError("files must contain unique uploaded files")
        if owner is None:
            owner = file.instance_id
        if owner != file.instance_id:
            raise ValueError("files must belong to this instance")
        identifiers.append(file.id)
    body: dict[str, Any] = {
        "input": [{"type": "text", "text": text}],
        "deadline_seconds": duration,
    }
    if identifiers:
        body["attachment_ids"] = identifiers
    return body


def _upload_source(
    name_or_path: Union[str, Path],
    stream: Optional[BinaryIO],
    size_bytes: int,
) -> tuple[str, BinaryIO, int]:
    if stream is None:
        path = Path(name_or_path)
        if not path.is_file():
            raise ValueError("upload path must be a regular file")
        name = filename(path.name)
        # Upload owns this stream after the metadata read succeeds.
        # pylint: disable-next=consider-using-with
        source = path.open("rb")
        try:
            return name, source, path.stat().st_size
        except BaseException:
            source.close()
            raise
    try:
        if (
            isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes < -1
        ):
            raise ValueError("size_bytes must be nonnegative or -1")
        return filename(name_or_path), stream, size_bytes
    except BaseException:
        stream.close()
        raise


def _uploaded(data: dict, identifier: str, size: int) -> UploadedFile:
    uploaded = UploadedFile.from_dict(data)
    if uploaded.instance_id != identifier or (
        size >= 0 and uploaded.size_bytes != size
    ):
        raise SandboxAPIError(
            "Uploaded file does not match the instance or size",
            code="INVALID_RESPONSE",
        )
    return uploaded


class AgentsClient:
    def __init__(self, transport: Transport):
        self._transport = transport

    def template_config(self) -> AgentTemplateConfig:
        return AgentTemplateConfig.from_dict(
            self._transport.request(
                "GET",
                AGENT + "/template-config",
                agent=True,
            ),
        )

    def launch_async(self, request: LaunchRequest) -> LaunchOperation:
        """Accept launch without waiting for the instance to become ready."""
        return self._launch(request)

    def _launch(
        self,
        request: LaunchRequest,
        timeout: Optional[float] = None,
    ) -> LaunchOperation:
        data = self._transport.request(
            "POST",
            AGENT + "/instances",
            json=request.to_dict(),
            agent=True,
            timeout=timeout,
        )
        return LaunchOperation(
            self,
            _response_id(data, "instance_id"),
            _response_id(data, "operation_id"),
        )

    def launch(
        self,
        request: LaunchRequest,
        timeout: float = 600,
    ) -> AgentHandle:
        end = deadline(timeout)
        operation = self._launch(
            request,
            min(self._transport.timeout, remaining(end, "launch", "PENDING")),
        )
        return operation.wait(
            remaining(end, operation.operation_id, "PENDING"),
        )

    def list_instances(
        self,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentInstanceInfo]:
        data = self._transport.request(
            "GET",
            AGENT + "/instances",
            params=_page_params(limit, cursor),
            agent=True,
        )
        return AgentPage[AgentInstanceInfo].from_dict(data)

    def get_instance(self, instance_id: str) -> AgentInstanceInfo:
        return AgentInstanceInfo.from_dict(
            self._transport.request(
                "GET",
                AGENT + "/instances/" + resource_id(instance_id),
                agent=True,
            ),
        )

    def connect(self, instance_id: str) -> AgentHandle:
        return self._connect(instance_id)

    def _connect(
        self,
        instance_id: str,
        timeout: Optional[float] = None,
    ) -> AgentHandle:
        data = self._transport.request(
            "GET",
            AGENT + "/instances/" + resource_id(instance_id),
            timeout=timeout,
            agent=True,
        )
        info = AgentInstanceInfo.from_dict(data)
        if info.state != "READY":
            raise SandboxAPIError(
                f"Instance {instance_id} is not ready",
                code="INSTANCE_NOT_READY",
            )
        return AgentHandle(
            self._transport,
            instance_id,
            required(info.default_session_id, "default_session_id"),
            info,
        )

    def release(self, instance_id: str) -> OperationHandle:
        data = self._transport.request(
            "DELETE",
            AGENT + "/instances/" + resource_id(instance_id),
            agent=True,
        )
        return self.operation(_response_id(data, "operation_id"))

    def operation(self, operation_id: str) -> OperationHandle:
        return OperationHandle(self._transport, operation_id)

    def session(self, session_id: str) -> SessionHandle:
        return SessionHandle(self._transport, session_id)

    def turn(self, turn_id: str) -> TurnHandle:
        return TurnHandle(self._transport, turn_id)

    def list_sessions(
        self,
        instance_id: str,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentSessionInfo]:
        data = self._transport.request(
            "GET",
            AGENT + "/instances/" + resource_id(instance_id) + "/sessions",
            params=_page_params(limit, cursor),
            agent=True,
        )
        return AgentPage[AgentSessionInfo].from_dict(data)


class LaunchOperation:
    def __init__(
        self,
        agents: AgentsClient,
        instance_id: str,
        operation_id: str,
    ):
        self._agents = agents
        self.instance_id = instance_id
        self.operation_id = operation_id

    def wait(self, timeout: float = 600) -> AgentHandle:
        end = deadline(timeout)
        self._agents.operation(self.operation_id).wait(
            remaining(end, self.operation_id, "PENDING"),
        )
        budget = remaining(end, self.operation_id, "SUCCEEDED")
        try:
            # Internal SDK coordination preserves transport/resource ownership.
            # pylint: disable-next=protected-access
            handle = self._agents._connect(
                self.instance_id,
                # Internal SDK coordination preserves transport/resource ownership.
                # pylint: disable-next=protected-access
                min(self._agents._transport.timeout, budget),
            )
        except SandboxAPIError as error:
            if (
                error.code == "REQUEST_TIMEOUT"
                # Internal SDK coordination preserves transport/resource ownership.
                # pylint: disable-next=protected-access
                and budget <= self._agents._transport.timeout
            ):
                raise SandboxWaitTimeoutError(
                    self.operation_id,
                    "SUCCEEDED",
                ) from error
            raise
        remaining(end, self.operation_id, "SUCCEEDED")
        return handle


class AgentHandle:
    def __init__(
        self,
        transport: Transport,
        instance_id: str,
        default_session_id: str,
        info: Optional[AgentInstanceInfo] = None,
    ):
        resource_id(instance_id)
        self.id = instance_id
        self._transport = transport
        self._info = info
        self.default_session = SessionHandle(
            transport,
            default_session_id,
            instance_id,
        )

    def get(self) -> AgentInstanceInfo:
        self._info = AgentsClient(self._transport).get_instance(self.id)
        return self._info

    def get_info(self) -> AgentInstanceInfo:
        return self.get()

    def new_session(self) -> SessionHandle:
        data = self._transport.request(
            "POST",
            AGENT + "/instances/" + resource_id(self.id) + "/sessions",
            json={},
            agent=True,
        )
        return SessionHandle(
            self._transport,
            _response_id(data, "session_id"),
            self.id,
        )

    def list_sessions(
        self,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentSessionInfo]:
        return AgentsClient(self._transport).list_sessions(
            self.id,
            limit,
            cursor,
        )

    def upload(
        self,
        name_or_path: Union[str, Path],
        stream: Optional[BinaryIO] = None,
        size_bytes: int = -1,
    ) -> UploadedFile:
        """Stream a regular file or owned binary stream; the stream is always closed."""
        name, source, size = _upload_source(name_or_path, stream, size_bytes)
        try:
            info = self._info if self._info is not None else self.get()
            limit = (
                info.max_upload_bytes
                if info.max_upload_bytes is not None
                else _DEFAULT_UPLOAD_LIMIT
            )
            if size > limit:
                raise ValueError("upload exceeds the instance upload limit")
            headers = {"Content-Type": "application/octet-stream"}
            if size >= 0:
                headers["Content-Length"] = str(size)
            data = self._transport.request(
                "POST",
                AGENT + "/instances/" + resource_id(self.id) + "/files",
                params={"name": name},
                content=bounded_stream(source, limit, size),
                headers=headers,
                agent=True,
            )
            return _uploaded(data, self.id, size)
        finally:
            source.close()

    def release(self) -> OperationHandle:
        return AgentsClient(self._transport).release(self.id)


class SessionHandle:
    def __init__(
        self,
        transport: Transport,
        session_id: str,
        instance_id: Optional[str] = None,
    ):
        self.id = session_id
        self._transport = transport
        self._instance_id = instance_id
        self._path = AGENT + "/sessions/" + resource_id(session_id) + "/turns"

    def submit(self, text: str, deadline_seconds: int = 120) -> TurnHandle:
        return self.submit_with_files(text, (), deadline_seconds)

    def submit_with_files(
        self,
        text: str,
        files: Sequence[UploadedFile],
        deadline_seconds: int = 120,
    ) -> TurnHandle:
        body = _prompt(text, files, deadline_seconds, self._instance_id)
        data = self._transport.request(
            "POST",
            self._path,
            json=body,
            agent=True,
        )
        return TurnHandle(self._transport, _response_id(data, "turn_id"))

    def list_turns(
        self,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentTurnInfo]:
        data = self._transport.request(
            "GET",
            self._path,
            params=_page_params(limit, cursor),
            agent=True,
        )
        return AgentPage[AgentTurnInfo].from_dict(data)


class OperationHandle:
    def __init__(self, transport: Transport, operation_id: str):
        self.id = operation_id
        self._transport = transport
        self._path = AGENT + "/operations/" + resource_id(operation_id)

    def get(self) -> AgentOperationInfo:
        return AgentOperationInfo.from_dict(
            self._transport.request("GET", self._path, agent=True),
        )

    def wait(self, timeout: float = 600) -> AgentOperationInfo:
        info = AgentOperationInfo.from_dict(
            _wait(
                self._transport,
                self._path,
                self.id,
                timeout,
                _OPERATION_TERMINAL,
            ),
        )
        return _operation_result(info)


class TurnHandle:
    def __init__(self, transport: Transport, turn_id: str):
        self.id = turn_id
        self._transport = transport
        self._path = AGENT + "/turns/" + resource_id(turn_id)

    def get(self) -> TurnResult:
        return TurnResult.from_dict(
            self._transport.request("GET", self._path, agent=True),
        )

    def wait(self, timeout: float = 180) -> TurnResult:
        return TurnResult.from_dict(
            _wait(
                self._transport,
                self._path,
                self.id,
                timeout,
                _TURN_TERMINAL,
            ),
        )

    def cancel(self) -> TurnResult:
        """Request cancellation; only returned CANCELLED confirms it."""
        return TurnResult.from_dict(
            self._transport.request(
                "POST",
                self._path + "/cancel",
                agent=True,
            ),
        )

    def subscribe(
        self,
        callback=None,
        after_sequence: int = 0,
    ) -> EventSubscription:
        return EventSubscription(
            self._transport,
            self._path,
            self.id,
            after_sequence,
            callback,
        )


class AsyncAgentsClient:
    def __init__(self, transport: AsyncTransport):
        self._transport = transport

    async def template_config(self) -> AgentTemplateConfig:
        return AgentTemplateConfig.from_dict(
            await self._transport.request(
                "GET",
                AGENT + "/template-config",
                agent=True,
            ),
        )

    async def launch_async(
        self,
        request: LaunchRequest,
    ) -> AsyncLaunchOperation:
        """Accept a launch operation without waiting for instance readiness."""
        return await self._launch(request)

    async def _launch(
        self,
        request: LaunchRequest,
        timeout: Optional[float] = None,
    ) -> AsyncLaunchOperation:
        data = await self._transport.request(
            "POST",
            AGENT + "/instances",
            json=request.to_dict(),
            agent=True,
            timeout=timeout,
        )
        return AsyncLaunchOperation(
            self,
            _response_id(data, "instance_id"),
            _response_id(data, "operation_id"),
        )

    async def launch(
        self,
        request: LaunchRequest,
        timeout: float = 600,
    ) -> AsyncAgentHandle:
        end = deadline(timeout)
        operation = await self._launch(
            request,
            min(self._transport.timeout, remaining(end, "launch", "PENDING")),
        )
        return await operation.wait(
            remaining(end, operation.operation_id, "PENDING"),
        )

    async def list_instances(
        self,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentInstanceInfo]:
        data = await self._transport.request(
            "GET",
            AGENT + "/instances",
            params=_page_params(limit, cursor),
            agent=True,
        )
        return AgentPage[AgentInstanceInfo].from_dict(data)

    async def get_instance(self, instance_id: str) -> AgentInstanceInfo:
        return AgentInstanceInfo.from_dict(
            await self._transport.request(
                "GET",
                AGENT + "/instances/" + resource_id(instance_id),
                agent=True,
            ),
        )

    async def connect(self, instance_id: str) -> AsyncAgentHandle:
        return await self._connect(instance_id)

    async def _connect(
        self,
        instance_id: str,
        timeout: Optional[float] = None,
    ) -> AsyncAgentHandle:
        data = await self._transport.request(
            "GET",
            AGENT + "/instances/" + resource_id(instance_id),
            timeout=timeout,
            agent=True,
        )
        info = AgentInstanceInfo.from_dict(data)
        if info.state != "READY":
            raise SandboxAPIError(
                f"Instance {instance_id} is not ready",
                code="INSTANCE_NOT_READY",
            )
        return AsyncAgentHandle(
            self._transport,
            instance_id,
            required(info.default_session_id, "default_session_id"),
            info,
        )

    async def release(self, instance_id: str) -> AsyncOperationHandle:
        data = await self._transport.request(
            "DELETE",
            AGENT + "/instances/" + resource_id(instance_id),
            agent=True,
        )
        return self.operation(_response_id(data, "operation_id"))

    def operation(self, operation_id: str) -> AsyncOperationHandle:
        return AsyncOperationHandle(self._transport, operation_id)

    def session(self, session_id: str) -> AsyncSessionHandle:
        return AsyncSessionHandle(self._transport, session_id)

    def turn(self, turn_id: str) -> AsyncTurnHandle:
        return AsyncTurnHandle(self._transport, turn_id)

    async def list_sessions(
        self,
        instance_id: str,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentSessionInfo]:
        data = await self._transport.request(
            "GET",
            AGENT + "/instances/" + resource_id(instance_id) + "/sessions",
            params=_page_params(limit, cursor),
            agent=True,
        )
        return AgentPage[AgentSessionInfo].from_dict(data)


class AsyncLaunchOperation:
    def __init__(
        self,
        agents: AsyncAgentsClient,
        instance_id: str,
        operation_id: str,
    ):
        self._agents = agents
        self.instance_id = instance_id
        self.operation_id = operation_id

    async def wait(self, timeout: float = 600) -> AsyncAgentHandle:
        end = deadline(timeout)
        await self._agents.operation(self.operation_id).wait(
            remaining(end, self.operation_id, "PENDING"),
        )
        budget = remaining(end, self.operation_id, "SUCCEEDED")
        try:
            # Internal SDK coordination preserves transport/resource ownership.
            # pylint: disable-next=protected-access
            handle = await self._agents._connect(
                self.instance_id,
                # Internal SDK coordination preserves transport/resource ownership.
                # pylint: disable-next=protected-access
                min(self._agents._transport.timeout, budget),
            )
        except SandboxAPIError as error:
            if (
                error.code == "REQUEST_TIMEOUT"
                # Internal SDK coordination preserves transport/resource ownership.
                # pylint: disable-next=protected-access
                and budget <= self._agents._transport.timeout
            ):
                raise SandboxWaitTimeoutError(
                    self.operation_id,
                    "SUCCEEDED",
                ) from error
            raise
        remaining(end, self.operation_id, "SUCCEEDED")
        return handle


class AsyncAgentHandle:
    def __init__(
        self,
        transport: AsyncTransport,
        instance_id: str,
        default_session_id: str,
        info: Optional[AgentInstanceInfo] = None,
    ):
        resource_id(instance_id)
        self.id = instance_id
        self._transport = transport
        self._info = info
        self.default_session = AsyncSessionHandle(
            transport,
            default_session_id,
            instance_id,
        )

    async def get(self) -> AgentInstanceInfo:
        self._info = await AsyncAgentsClient(self._transport).get_instance(
            self.id,
        )
        return self._info

    async def get_info(self) -> AgentInstanceInfo:
        return await self.get()

    async def new_session(self) -> AsyncSessionHandle:
        data = await self._transport.request(
            "POST",
            AGENT + "/instances/" + resource_id(self.id) + "/sessions",
            json={},
            agent=True,
        )
        return AsyncSessionHandle(
            self._transport,
            _response_id(data, "session_id"),
            self.id,
        )

    async def list_sessions(
        self,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentSessionInfo]:
        return await AsyncAgentsClient(self._transport).list_sessions(
            self.id,
            limit,
            cursor,
        )

    async def upload(
        self,
        name_or_path: Union[str, Path],
        stream: Optional[BinaryIO] = None,
        size_bytes: int = -1,
    ) -> UploadedFile:
        """Stream a regular file or owned binary stream; the stream is always closed."""
        name, source, size = _upload_source(name_or_path, stream, size_bytes)
        chunks = None
        try:
            info = self._info if self._info is not None else await self.get()
            limit = (
                info.max_upload_bytes
                if info.max_upload_bytes is not None
                else _DEFAULT_UPLOAD_LIMIT
            )
            if size > limit:
                raise ValueError("upload exceeds the instance upload limit")
            headers = {"Content-Type": "application/octet-stream"}
            if size >= 0:
                headers["Content-Length"] = str(size)
            chunks = bounded_stream(source, limit, size)
            sentinel = object()

            async def content():
                while True:
                    read = asyncio.create_task(
                        asyncio.to_thread(next, chunks, sentinel),
                    )
                    try:
                        chunk = await asyncio.shield(read)
                    except asyncio.CancelledError:
                        # Finish the running read before closing its owned stream.
                        await read
                        raise
                    if chunk is sentinel:
                        return
                    yield chunk

            data = await self._transport.request(
                "POST",
                AGENT + "/instances/" + resource_id(self.id) + "/files",
                params={"name": name},
                content=content(),
                headers=headers,
                agent=True,
            )
            return _uploaded(data, self.id, size)
        finally:
            if chunks is not None:
                chunks.close()
            source.close()

    async def release(self) -> AsyncOperationHandle:
        return await AsyncAgentsClient(self._transport).release(self.id)


class AsyncSessionHandle:
    def __init__(
        self,
        transport: AsyncTransport,
        session_id: str,
        instance_id: Optional[str] = None,
    ):
        self.id = session_id
        self._transport = transport
        self._instance_id = instance_id
        self._path = AGENT + "/sessions/" + resource_id(session_id) + "/turns"

    async def submit(
        self,
        text: str,
        deadline_seconds: int = 120,
    ) -> AsyncTurnHandle:
        return await self.submit_with_files(text, (), deadline_seconds)

    async def submit_with_files(
        self,
        text: str,
        files: Sequence[UploadedFile],
        deadline_seconds: int = 120,
    ) -> AsyncTurnHandle:
        body = _prompt(text, files, deadline_seconds, self._instance_id)
        data = await self._transport.request(
            "POST",
            self._path,
            json=body,
            agent=True,
        )
        return AsyncTurnHandle(self._transport, _response_id(data, "turn_id"))

    async def list_turns(
        self,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> AgentPage[AgentTurnInfo]:
        data = await self._transport.request(
            "GET",
            self._path,
            params=_page_params(limit, cursor),
            agent=True,
        )
        return AgentPage[AgentTurnInfo].from_dict(data)


class AsyncOperationHandle:
    def __init__(self, transport: AsyncTransport, operation_id: str):
        self.id = operation_id
        self._transport = transport
        self._path = AGENT + "/operations/" + resource_id(operation_id)

    async def get(self) -> AgentOperationInfo:
        return AgentOperationInfo.from_dict(
            await self._transport.request("GET", self._path, agent=True),
        )

    async def wait(self, timeout: float = 600) -> AgentOperationInfo:
        info = AgentOperationInfo.from_dict(
            await _await(
                self._transport,
                self._path,
                self.id,
                timeout,
                _OPERATION_TERMINAL,
            ),
        )
        return _operation_result(info)


class AsyncTurnHandle:
    def __init__(self, transport: AsyncTransport, turn_id: str):
        self.id = turn_id
        self._transport = transport
        self._path = AGENT + "/turns/" + resource_id(turn_id)

    async def get(self) -> TurnResult:
        return TurnResult.from_dict(
            await self._transport.request("GET", self._path, agent=True),
        )

    async def wait(self, timeout: float = 180) -> TurnResult:
        return TurnResult.from_dict(
            await _await(
                self._transport,
                self._path,
                self.id,
                timeout,
                _TURN_TERMINAL,
            ),
        )

    async def cancel(self) -> TurnResult:
        """Request cancellation; only returned CANCELLED confirms it."""
        return TurnResult.from_dict(
            await self._transport.request(
                "POST",
                self._path + "/cancel",
                agent=True,
            ),
        )

    def subscribe(
        self,
        callback=None,
        after_sequence: int = 0,
    ) -> AsyncEventSubscription:
        return AsyncEventSubscription(
            self._transport,
            self._path,
            self.id,
            after_sequence,
            callback,
        )
