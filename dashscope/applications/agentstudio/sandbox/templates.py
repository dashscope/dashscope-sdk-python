# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Personal sandbox templates and explicit build polling."""

import asyncio
import time
from typing import List

from .exceptions import SandboxAPIError, SandboxWaitTimeoutError
from .models import (
    BuildStatus,
    OfficialImage,
    TemplateCreateRequest,
    TemplateInfo,
    TemplateUpdateRequest,
)
from .transport import SANDBOX, AsyncTransport, Transport
from ._validation import deadline, remaining, resource_id, seconds

_FAILED_BUILDS = {"ERROR", "FAILED", "CANCELLED", "CANCELED"}


def _path(template_id: str) -> str:
    return SANDBOX + "/templates/" + resource_id(template_id)


def _list(data) -> List[TemplateInfo]:
    if not isinstance(data, list):
        raise SandboxAPIError(
            "Template list must be an array",
            code="INVALID_RESPONSE",
        )
    return [TemplateInfo.from_dict(item) for item in data]


def _creation_fields(request: TemplateCreateRequest, resolved) -> dict:
    fields = request.to_dict()
    if request.image is None:
        return fields
    image_name = request.image.image_name
    exact_url = request.from_image
    # Only accept an exact, internally consistent image resolution.
    if (
        # pylint: disable-next=too-many-boolean-expressions
        not isinstance(resolved, dict)
        or resolved.get("imageName") != image_name
        or not isinstance(resolved.get("imageUrl"), str)
        or not resolved["imageUrl"].strip()
        or (exact_url is not None and resolved["imageUrl"] != exact_url)
    ):
        raise SandboxAPIError(
            "Official image resolution did not match the selected image",
            code="INVALID_RESPONSE",
        )
    if request.image.supports_agent:
        fields["harnessType"] = (
            "dsh"
            if request.image is OfficialImage.DEEPSEEK_HARNESS
            else "openclaw"
        )
        fields["imageType"] = "MANAGED"
    fields["fromImage"] = resolved["imageUrl"]
    fields.setdefault("imageName", image_name)
    return fields


def _check_build(status: BuildStatus) -> bool:
    normalized = status.status.upper()
    if normalized in _FAILED_BUILDS:
        raise SandboxAPIError(
            "Template build failed",
            code="TEMPLATE_BUILD_FAILED",
            body=status.to_dict(),
        )
    return normalized == "READY"


class TemplatesClient:
    def __init__(self, transport: Transport):
        self._http = transport

    def create(self, request: TemplateCreateRequest) -> TemplateInfo:
        resolved = None
        if request.image is not None:
            # Resolve the official catalog first to avoid creating the
            # wrong template under multiple versions or a broken catalog.
            params = (
                {"imageUrl": request.from_image}
                if request.from_image is not None
                else None
            )
            resolved = self._http.request(
                "GET",
                SANDBOX + "/images/" + request.image.image_name,
                params=params,
            )
        return TemplateInfo.from_dict(
            self._http.request(
                "POST",
                SANDBOX + "/v3/templates",
                json=_creation_fields(request, resolved),
            ),
        )

    def list(self, limit: int = 100, page_no: int = 1) -> List[TemplateInfo]:
        return _list(
            self._http.request(
                "GET",
                SANDBOX + "/v2/templates",
                params={
                    "limit": seconds(limit, "limit"),
                    "pageNo": seconds(page_no, "page_no"),
                },
            ),
        )

    def get(self, template_id: str) -> TemplateInfo:
        return TemplateInfo.from_dict(
            self._http.request("GET", _path(template_id)),
        )

    def update(
        self,
        template_id: str,
        request: TemplateUpdateRequest,
    ) -> TemplateInfo:
        return TemplateInfo.from_dict(
            self._http.request(
                "PUT",
                _path(template_id),
                json=request.to_dict(),
            ),
        )

    def build_status(self, template_id: str, build_id: str) -> BuildStatus:
        return BuildStatus.from_dict(
            self._http.request(
                "GET",
                _path(template_id)
                + "/builds/"
                + resource_id(build_id)
                + "/status",
            ),
        )

    def wait_ready(
        self,
        template_id: str,
        build_id: str,
        timeout: float = 600,
    ) -> BuildStatus:
        path = (
            _path(template_id) + "/builds/" + resource_id(build_id) + "/status"
        )
        end = deadline(timeout)
        last_status = None
        while True:
            budget = remaining(end, template_id, last_status)
            try:
                status = BuildStatus.from_dict(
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
                        template_id,
                        last_status,
                    ) from error
                raise
            last_status = status.status
            remaining(end, template_id, last_status)
            if _check_build(status):
                return status
            time.sleep(
                min(
                    self._http.poll_interval,
                    remaining(end, template_id, last_status),
                ),
            )

    def delete(self, template_id: str) -> None:
        self._http.request("DELETE", _path(template_id))


class AsyncTemplatesClient:
    def __init__(self, transport: AsyncTransport):
        self._http = transport

    async def create(self, request: TemplateCreateRequest) -> TemplateInfo:
        resolved = None
        if request.image is not None:
            params = (
                {"imageUrl": request.from_image}
                if request.from_image is not None
                else None
            )
            resolved = await self._http.request(
                "GET",
                SANDBOX + "/images/" + request.image.image_name,
                params=params,
            )
        return TemplateInfo.from_dict(
            await self._http.request(
                "POST",
                SANDBOX + "/v3/templates",
                json=_creation_fields(request, resolved),
            ),
        )

    async def list(
        self,
        limit: int = 100,
        page_no: int = 1,
    ) -> List[TemplateInfo]:
        return _list(
            await self._http.request(
                "GET",
                SANDBOX + "/v2/templates",
                params={
                    "limit": seconds(limit, "limit"),
                    "pageNo": seconds(page_no, "page_no"),
                },
            ),
        )

    async def get(self, template_id: str) -> TemplateInfo:
        return TemplateInfo.from_dict(
            await self._http.request("GET", _path(template_id)),
        )

    async def update(
        self,
        template_id: str,
        request: TemplateUpdateRequest,
    ) -> TemplateInfo:
        return TemplateInfo.from_dict(
            await self._http.request(
                "PUT",
                _path(template_id),
                json=request.to_dict(),
            ),
        )

    async def build_status(
        self,
        template_id: str,
        build_id: str,
    ) -> BuildStatus:
        return BuildStatus.from_dict(
            await self._http.request(
                "GET",
                _path(template_id)
                + "/builds/"
                + resource_id(build_id)
                + "/status",
            ),
        )

    async def wait_ready(
        self,
        template_id: str,
        build_id: str,
        timeout: float = 600,
    ) -> BuildStatus:
        path = (
            _path(template_id) + "/builds/" + resource_id(build_id) + "/status"
        )
        end = deadline(timeout)
        last_status = None
        while True:
            budget = remaining(end, template_id, last_status)
            try:
                status = BuildStatus.from_dict(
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
                        template_id,
                        last_status,
                    ) from error
                raise
            last_status = status.status
            remaining(end, template_id, last_status)
            if _check_build(status):
                return status
            await asyncio.sleep(
                min(
                    self._http.poll_interval,
                    remaining(end, template_id, last_status),
                ),
            )

    async def delete(self, template_id: str) -> None:
        await self._http.request("DELETE", _path(template_id))
