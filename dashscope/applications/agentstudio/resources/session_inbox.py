# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Session steering inbox resources."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from dashscope.applications.agentstudio.types import (
    InboxList,
    InboxPatchResult,
)
from dashscope.applications.agentstudio.types.params import InboxPatchParams


def _inbox_path(session_id: str) -> str:
    if not session_id:
        raise ValueError("session_id is required")
    return f"/sessions/{session_id}/inbox"


def _item_path(session_id: str, event_id: str) -> str:
    if not session_id:
        raise ValueError("session_id is required")
    if not event_id:
        raise ValueError("event_id is required")
    return f"/sessions/{session_id}/inbox/events/{event_id}"


def _edit_body(
    content: Sequence[Mapping[str, Any]],
    expected_version: int,
) -> dict[str, Any]:
    if not content:
        raise ValueError("content must contain at least one block")
    if (
        not isinstance(expected_version, int)
        or isinstance(expected_version, bool)
        or expected_version < 0
    ):
        raise ValueError("expected_version must be a non-negative integer")
    return InboxPatchParams(
        content=content,
        expected_version=expected_version,
    ).to_dict()


class SessionInbox:
    """Synchronous waiting-message queue for AgentStudio steering."""

    def __init__(self, client) -> None:
        self._client = client

    def list(self, session_id: str) -> InboxList:
        """Return ordered pending items and the steered projection."""

        response = self._client.transport.request(
            "GET",
            _inbox_path(session_id),
        )
        return InboxList(**(response.data or {}))

    def steer(self, session_id: str, event_id: str) -> InboxPatchResult:
        """Guide a pending message into the current running turn."""

        response = self._client.transport.request(
            "POST",
            f"{_item_path(session_id, event_id)}/steer",
            json={},
        )
        return InboxPatchResult(**(response.data or {}))

    def edit(
        self,
        session_id: str,
        event_id: str,
        content: Sequence[Mapping[str, Any]],
        expected_version: int,
    ) -> InboxPatchResult:
        """Replace pending content with optimistic version checking."""

        response = self._client.transport.request(
            "POST",
            _item_path(session_id, event_id),
            json=_edit_body(content, expected_version),
        )
        return InboxPatchResult(**(response.data or {}))

    def cancel(self, session_id: str, event_id: str) -> dict[str, Any]:
        """Withdraw a pending next_turn message."""

        response = self._client.transport.request(
            "DELETE",
            _item_path(session_id, event_id),
        )
        return response.data or {}


class AsyncSessionInbox:
    """Asynchronous waiting-message queue for AgentStudio steering."""

    def __init__(self, client) -> None:
        self._client = client

    async def list(self, session_id: str) -> InboxList:
        """Return ordered pending items and the steered projection."""

        response = await self._client.transport.request(
            "GET",
            _inbox_path(session_id),
        )
        return InboxList(**(response.data or {}))

    async def steer(self, session_id: str, event_id: str) -> InboxPatchResult:
        """Guide a pending message into the current running turn."""

        response = await self._client.transport.request(
            "POST",
            f"{_item_path(session_id, event_id)}/steer",
            json={},
        )
        return InboxPatchResult(**(response.data or {}))

    async def edit(
        self,
        session_id: str,
        event_id: str,
        content: Sequence[Mapping[str, Any]],
        expected_version: int,
    ) -> InboxPatchResult:
        """Replace pending content with optimistic version checking."""

        response = await self._client.transport.request(
            "POST",
            _item_path(session_id, event_id),
            json=_edit_body(content, expected_version),
        )
        return InboxPatchResult(**(response.data or {}))

    async def cancel(self, session_id: str, event_id: str) -> dict[str, Any]:
        """Withdraw a pending next_turn message."""

        response = await self._client.transport.request(
            "DELETE",
            _item_path(session_id, event_id),
        )
        return response.data or {}
