# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Template file storage with streamed uploads and atomic downloads."""

import asyncio
import os
import tempfile
import time
from pathlib import Path
from typing import Union

from .exceptions import SandboxAPIError, SandboxWaitTimeoutError
from .models import TemplateFile, UploadRequest, UploadTicket
from .transport import (
    FILES,
    AsyncTransport,
    Transport,
    _require_live_signed_upload,
)
from ._validation import deadline, filename, remaining, resource_id

_SOURCE = "sandbox_template"
_FAILED_FILES = {"rejected", "type_rejected", "failed", "deleted"}
PathLike = Union[str, os.PathLike]


def _path(file_id: str) -> str:
    return FILES + "/" + resource_id(file_id)


def _check_file(file: TemplateFile) -> bool:
    if file.status in _FAILED_FILES:
        raise SandboxAPIError(
            "Template file is " + file.status,
            code="FILE_" + file.status.upper(),
            body=file.to_dict(),
        )
    return file.status == "available"


def _upload_path(path: PathLike) -> Path:
    result = Path(path)
    filename(result.name)
    return result


class TemplateFilesClient:
    def __init__(self, transport: Transport):
        self._http = transport

    def upload(self, path: PathLike) -> TemplateFile:
        source = _upload_path(path)
        try:
            with source.open("rb") as input_file:
                # Hand the file handle directly to the multipart encoder
                # to avoid reading the whole file into memory.
                data = self._http.request(
                    "POST",
                    FILES,
                    files=[
                        ("source", (None, _SOURCE)),
                        (
                            "file",
                            (
                                source.name,
                                input_file,
                                "application/octet-stream",
                            ),
                        ),
                    ],
                )
        except OSError as error:
            raise SandboxAPIError(
                "Cannot read the upload file",
                code="FILE_IO_ERROR",
            ) from error
        return TemplateFile.from_dict(data)

    def get(self, file_id: str) -> TemplateFile:
        return TemplateFile.from_dict(
            self._http.request("GET", _path(file_id)),
        )

    def wait_available(
        self,
        file_id: str,
        timeout: float = 600,
    ) -> TemplateFile:
        path = _path(file_id)
        end = deadline(timeout)
        last_status = None
        while True:
            budget = remaining(end, file_id, last_status)
            try:
                file = TemplateFile.from_dict(
                    self._http.request(
                        "GET",
                        path,
                        timeout=min(self._http.timeout, budget),
                    ),
                )
            except SandboxAPIError as error:
                if (
                    error.code == "REQUEST_TIMEOUT"
                    and budget <= self._http.timeout
                ):
                    raise SandboxWaitTimeoutError(
                        file_id,
                        last_status,
                    ) from error
                raise
            last_status = file.status
            remaining(end, file_id, last_status)
            if _check_file(file):
                return file
            time.sleep(
                min(
                    self._http.poll_interval,
                    remaining(end, file_id, last_status),
                ),
            )

    def prepare_upload(self, request: UploadRequest) -> UploadTicket:
        _require_live_signed_upload()
        fields = request.to_dict()
        fields["source"] = _SOURCE
        return UploadTicket.from_dict(
            self._http.request("POST", FILES, json=fields),
        )

    def upload_content(self, ticket: UploadTicket, path: PathLike) -> None:
        try:
            self._http.put_signed(ticket.upload_url, _upload_path(path))
        except OSError as error:
            raise SandboxAPIError(
                "Cannot read the upload file",
                code="FILE_IO_ERROR",
            ) from error

    def complete(self, file_id: str) -> TemplateFile:
        return TemplateFile.from_dict(
            self._http.request("POST", _path(file_id) + "/complete"),
        )

    def download(self, file_id: str, target: PathLike) -> Path:
        path = _path(file_id) + "/content"
        target = Path(target)
        temporary = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".bailian-download-",
                suffix=".part",
                dir=str(target.absolute().parent),
            )
            temporary = Path(temporary_name)
            with os.fdopen(descriptor, "wb") as output:
                with self._http.stream(
                    "GET",
                    path,
                    headers={"Accept": "application/octet-stream"},
                ) as response:
                    for chunk in response.iter_bytes(chunk_size=64 * 1024):
                        output.write(chunk)
            # A temp file in the same directory makes the replacement
            # atomic; the original survives failures.
            os.replace(temporary, target)
            return target
        except OSError as error:
            raise SandboxAPIError(
                "Cannot save the downloaded file",
                code="FILE_IO_ERROR",
            ) from error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def delete(self, file_id: str) -> None:
        self._http.request("DELETE", _path(file_id))


class AsyncTemplateFilesClient:
    def __init__(self, transport: AsyncTransport):
        self._http = transport

    async def upload(self, path: PathLike) -> TemplateFile:
        source = _upload_path(path)
        try:
            with source.open("rb") as input_file:
                data = await self._http.request(
                    "POST",
                    FILES,
                    files=[
                        ("source", (None, _SOURCE)),
                        (
                            "file",
                            (
                                source.name,
                                input_file,
                                "application/octet-stream",
                            ),
                        ),
                    ],
                )
        except OSError as error:
            raise SandboxAPIError(
                "Cannot read the upload file",
                code="FILE_IO_ERROR",
            ) from error
        return TemplateFile.from_dict(data)

    async def get(self, file_id: str) -> TemplateFile:
        return TemplateFile.from_dict(
            await self._http.request("GET", _path(file_id)),
        )

    async def wait_available(
        self,
        file_id: str,
        timeout: float = 600,
    ) -> TemplateFile:
        path = _path(file_id)
        end = deadline(timeout)
        last_status = None
        while True:
            budget = remaining(end, file_id, last_status)
            try:
                file = TemplateFile.from_dict(
                    await self._http.request(
                        "GET",
                        path,
                        timeout=min(self._http.timeout, budget),
                    ),
                )
            except SandboxAPIError as error:
                if (
                    error.code == "REQUEST_TIMEOUT"
                    and budget <= self._http.timeout
                ):
                    raise SandboxWaitTimeoutError(
                        file_id,
                        last_status,
                    ) from error
                raise
            last_status = file.status
            remaining(end, file_id, last_status)
            if _check_file(file):
                return file
            await asyncio.sleep(
                min(
                    self._http.poll_interval,
                    remaining(end, file_id, last_status),
                ),
            )

    async def prepare_upload(self, request: UploadRequest) -> UploadTicket:
        _require_live_signed_upload()
        fields = request.to_dict()
        fields["source"] = _SOURCE
        return UploadTicket.from_dict(
            await self._http.request("POST", FILES, json=fields),
        )

    async def upload_content(
        self,
        ticket: UploadTicket,
        path: PathLike,
    ) -> None:
        try:
            await self._http.put_signed(ticket.upload_url, _upload_path(path))
        except OSError as error:
            raise SandboxAPIError(
                "Cannot read the upload file",
                code="FILE_IO_ERROR",
            ) from error

    async def complete(self, file_id: str) -> TemplateFile:
        return TemplateFile.from_dict(
            await self._http.request("POST", _path(file_id) + "/complete"),
        )

    async def download(self, file_id: str, target: PathLike) -> Path:
        path = _path(file_id) + "/content"
        target = Path(target)
        temporary = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".bailian-download-",
                suffix=".part",
                dir=str(target.absolute().parent),
            )
            temporary = Path(temporary_name)
            with os.fdopen(descriptor, "wb") as output:
                async with self._http.stream(
                    "GET",
                    path,
                    headers={"Accept": "application/octet-stream"},
                ) as response:
                    async for chunk in response.aiter_bytes(
                        chunk_size=64 * 1024,
                    ):
                        await asyncio.to_thread(output.write, chunk)
            os.replace(temporary, target)
            return target
        except OSError as error:
            raise SandboxAPIError(
                "Cannot save the downloaded file",
                code="FILE_IO_ERROR",
            ) from error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    async def delete(self, file_id: str) -> None:
        await self._http.request("DELETE", _path(file_id))
