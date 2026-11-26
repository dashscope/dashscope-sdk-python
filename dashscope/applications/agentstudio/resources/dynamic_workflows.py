# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Published Dynamic Workflow definitions and fixed versions."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from dashscope.applications.agentstudio.pagination import (
    AsyncCursorPage,
    CursorPage,
    build_page,
)
from dashscope.applications.agentstudio.resources._helpers import (
    _coerce_dynamic_workflow,
)
from dashscope.applications.agentstudio.types import DynamicWorkflow
from dashscope.applications.agentstudio.types.params import (
    DynamicWorkflowCreateParams,
    DynamicWorkflowListParams,
    DynamicWorkflowUpdateParams,
    DynamicWorkflowVersionListParams,
    _NOT_GIVEN,
)

# Collection path relative to the shared AgentStudio transport base URL.
_PATH_DYNAMIC_WORKFLOWS = "/dynamic_workflows"


class DynamicWorkflows:
    """Manage published definitions; execution is initiated by Agent tools."""

    def __init__(self, client) -> None:
        self._client = client

    def create(
        self,
        *,
        name: str,
        script: str,
        description: Optional[str] = None,
        input_schema: Optional[Mapping[str, Any]] = None,
    ) -> DynamicWorkflow:
        body = DynamicWorkflowCreateParams(
            name=name,
            script=script,
            description=description,
            input_schema=input_schema,
        ).to_dict()
        resp = self._client.transport.request(
            "POST",
            _PATH_DYNAMIC_WORKFLOWS,
            json=body,
        )
        return _coerce_dynamic_workflow(resp.data)

    def retrieve(self, workflow_id: str) -> DynamicWorkflow:
        resp = self._client.transport.request(
            "GET",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}",
        )
        return _coerce_dynamic_workflow(resp.data)

    def update(
        self,
        workflow_id: str,
        *,
        name: Optional[str] = None,
        script: Optional[str] = None,
        description: Any = _NOT_GIVEN,
        input_schema: Any = _NOT_GIVEN,
    ) -> DynamicWorkflow:
        """Omitted fields stay unchanged; None clears description or schema."""
        body = DynamicWorkflowUpdateParams(
            name=name,
            script=script,
            description=description,
            input_schema=input_schema,
        ).to_dict()
        resp = self._client.transport.request(
            "POST",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}",
            json=body,
        )
        return _coerce_dynamic_workflow(resp.data)

    def archive(self, workflow_id: str) -> DynamicWorkflow:
        resp = self._client.transport.request(
            "POST",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}/archive",
        )
        return _coerce_dynamic_workflow(resp.data)

    def list(
        self,
        *,
        limit: Optional[int] = None,
        page: Optional[str] = None,
        include_archived: Optional[bool] = None,
    ) -> CursorPage[DynamicWorkflow]:
        params = DynamicWorkflowListParams(
            limit=limit,
            page=page,
            include_archived=include_archived,
        ).to_dict()
        resp = self._client.transport.request(
            "GET",
            _PATH_DYNAMIC_WORKFLOWS,
            params=params,
        )
        return build_page(
            payload=resp.data,
            item_factory=_coerce_dynamic_workflow,
            request_id=resp.request_id,
            fetch_next=lambda nxt: self.list(
                limit=limit,
                page=nxt,
                include_archived=include_archived,
            ),
        )

    def list_versions(
        self,
        workflow_id: str,
        *,
        limit: Optional[int] = None,
        page: Optional[str] = None,
    ) -> CursorPage[DynamicWorkflow]:
        params = DynamicWorkflowVersionListParams(
            limit=limit,
            page=page,
        ).to_dict()
        resp = self._client.transport.request(
            "GET",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}/versions",
            params=params,
        )
        return build_page(
            payload=resp.data,
            item_factory=_coerce_dynamic_workflow,
            request_id=resp.request_id,
            fetch_next=lambda nxt: self.list_versions(
                workflow_id,
                limit=limit,
                page=nxt,
            ),
        )

    def retrieve_version(
        self,
        workflow_id: str,
        version: int,
    ) -> DynamicWorkflow:
        resp = self._client.transport.request(
            "GET",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}/versions/{version}",
        )
        return _coerce_dynamic_workflow(resp.data)


class AsyncDynamicWorkflows:
    """Async management of published definitions and fixed versions."""

    def __init__(self, client) -> None:
        self._client = client

    async def create(
        self,
        *,
        name: str,
        script: str,
        description: Optional[str] = None,
        input_schema: Optional[Mapping[str, Any]] = None,
    ) -> DynamicWorkflow:
        body = DynamicWorkflowCreateParams(
            name=name,
            script=script,
            description=description,
            input_schema=input_schema,
        ).to_dict()
        resp = await self._client.transport.request(
            "POST",
            _PATH_DYNAMIC_WORKFLOWS,
            json=body,
        )
        return _coerce_dynamic_workflow(resp.data)

    async def retrieve(self, workflow_id: str) -> DynamicWorkflow:
        resp = await self._client.transport.request(
            "GET",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}",
        )
        return _coerce_dynamic_workflow(resp.data)

    async def update(
        self,
        workflow_id: str,
        *,
        name: Optional[str] = None,
        script: Optional[str] = None,
        description: Any = _NOT_GIVEN,
        input_schema: Any = _NOT_GIVEN,
    ) -> DynamicWorkflow:
        """Omitted fields stay unchanged; None clears description or schema."""
        body = DynamicWorkflowUpdateParams(
            name=name,
            script=script,
            description=description,
            input_schema=input_schema,
        ).to_dict()
        resp = await self._client.transport.request(
            "POST",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}",
            json=body,
        )
        return _coerce_dynamic_workflow(resp.data)

    async def archive(self, workflow_id: str) -> DynamicWorkflow:
        resp = await self._client.transport.request(
            "POST",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}/archive",
        )
        return _coerce_dynamic_workflow(resp.data)

    async def list(
        self,
        *,
        limit: Optional[int] = None,
        page: Optional[str] = None,
        include_archived: Optional[bool] = None,
    ) -> AsyncCursorPage[DynamicWorkflow]:
        params = DynamicWorkflowListParams(
            limit=limit,
            page=page,
            include_archived=include_archived,
        ).to_dict()
        resp = await self._client.transport.request(
            "GET",
            _PATH_DYNAMIC_WORKFLOWS,
            params=params,
        )

        async def fetch_next(nxt: str) -> AsyncCursorPage[DynamicWorkflow]:
            return await self.list(
                limit=limit,
                page=nxt,
                include_archived=include_archived,
            )

        return build_page(
            payload=resp.data,
            item_factory=_coerce_dynamic_workflow,
            request_id=resp.request_id,
            page_cls=AsyncCursorPage,
            fetch_next=fetch_next,
        )

    async def list_versions(
        self,
        workflow_id: str,
        *,
        limit: Optional[int] = None,
        page: Optional[str] = None,
    ) -> AsyncCursorPage[DynamicWorkflow]:
        params = DynamicWorkflowVersionListParams(
            limit=limit,
            page=page,
        ).to_dict()
        resp = await self._client.transport.request(
            "GET",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}/versions",
            params=params,
        )

        async def fetch_next(nxt: str) -> AsyncCursorPage[DynamicWorkflow]:
            return await self.list_versions(workflow_id, limit=limit, page=nxt)

        return build_page(
            payload=resp.data,
            item_factory=_coerce_dynamic_workflow,
            request_id=resp.request_id,
            page_cls=AsyncCursorPage,
            fetch_next=fetch_next,
        )

    async def retrieve_version(
        self,
        workflow_id: str,
        version: int,
    ) -> DynamicWorkflow:
        resp = await self._client.transport.request(
            "GET",
            f"{_PATH_DYNAMIC_WORKFLOWS}/{workflow_id}/versions/{version}",
        )
        return _coerce_dynamic_workflow(resp.data)
