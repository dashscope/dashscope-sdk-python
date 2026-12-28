# -*- coding: utf-8 -*-
"""SessionInbox protocol, models, wiring, and validation."""

from types import SimpleNamespace

import pytest

from dashscope.applications.agentstudio.resources.session_inbox import (
    AsyncSessionInbox,
    SessionInbox,
)
from dashscope.applications.agentstudio.resources.sessions import (
    AsyncSessions,
    Sessions,
)


LIST_PAYLOAD = {
    "items": [
        {
            "event_id": "sevt_1",
            "type": "message",
            "content": [{"type": "text", "text": "queued"}],
            "status": "pending",
            "delivery": "next_turn",
            "version": 0,
            "thread_id": "primary",
            "seq": 102,
            "created_at": 1765000000000,
            "received_at": 1765000000000,
        },
    ],
    "steered": [],
    "request_id": "req_inbox",
}


class SyncTransport:
    def __init__(self, payload=None):
        self.payload = payload if payload is not None else LIST_PAYLOAD
        self.calls = []

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        return SimpleNamespace(data=self.payload)


class AsyncTransport(SyncTransport):
    # pylint: disable-next=invalid-overridden-method
    async def request(self, method, path, **kwargs):  # type: ignore[override]
        self.calls.append((method, path, kwargs))
        return SimpleNamespace(data=self.payload)


def test_sync_inbox_full_surface_and_models():
    transport = SyncTransport()
    inbox = SessionInbox(SimpleNamespace(transport=transport))
    result = inbox.list("sesn_1")
    assert result.items[0].event_id == "sevt_1"
    assert result.items[0].delivery == "next_turn"
    assert result.steered == []

    transport.payload = {"event_id": "sevt_1"}
    steered = inbox.steer("sesn_1", "sevt_1")
    assert steered.event_id == "sevt_1"
    assert transport.calls[-1] == (
        "POST",
        "/sessions/sesn_1/inbox/events/sevt_1/steer",
        {"json": {}},
    )

    transport.payload = {"event_id": "sevt_1", "version": 3}
    edited = inbox.edit(
        "sesn_1",
        "sevt_1",
        [{"type": "text", "text": "edited"}],
        2,
    )
    assert edited.version == 3
    assert transport.calls[-1][2] == {
        "json": {
            "content": [{"type": "text", "text": "edited"}],
            "expected_version": 2,
        },
    }

    transport.payload = {}
    assert inbox.cancel("sesn_1", "sevt_1") == {}
    assert transport.calls[-1][0:2] == (
        "DELETE",
        "/sessions/sesn_1/inbox/events/sevt_1",
    )


@pytest.mark.asyncio
async def test_async_inbox_full_surface_and_sessions_wiring():
    transport = AsyncTransport()
    client = SimpleNamespace(transport=transport)
    sessions = AsyncSessions(client)
    result = await sessions.inbox.list("sesn_1")
    assert result.items[0].event_id == "sevt_1"
    await sessions.inbox.steer("sesn_1", "sevt_1")
    assert transport.calls[-1][2]["json"] == {}
    await sessions.inbox.edit(
        "sesn_1",
        "sevt_1",
        [{"type": "text", "text": "edited"}],
        0,
    )
    assert transport.calls[-1][2]["json"]["expected_version"] == 0
    await sessions.inbox.cancel("sesn_1", "sevt_1")
    assert transport.calls[-1][0] == "DELETE"


def test_sync_sessions_exposes_inbox():
    client = SimpleNamespace(transport=SyncTransport())
    sessions = Sessions(client)
    assert isinstance(sessions.inbox, SessionInbox)
    assert sessions.inbox.list("sesn_1").steered == []


@pytest.mark.parametrize(
    "method,args",
    [
        ("list", ("",)),
        ("steer", ("sesn_1", "")),
        ("edit", ("sesn_1", "sevt_1", [], 0)),
        ("edit", ("sesn_1", "sevt_1", [{"type": "text"}], -1)),
        ("cancel", ("sesn_1", "")),
    ],
)
def test_validation_happens_before_transport(method, args):
    transport = SyncTransport()
    inbox = SessionInbox(SimpleNamespace(transport=transport))
    with pytest.raises(ValueError):
        getattr(inbox, method)(*args)
    assert transport.calls == []


@pytest.mark.asyncio
async def test_async_validation_happens_before_transport():
    transport = AsyncTransport()
    inbox = AsyncSessionInbox(SimpleNamespace(transport=transport))
    with pytest.raises(ValueError):
        await inbox.steer("sesn_1", "")
    with pytest.raises(ValueError):
        await inbox.edit("sesn_1", "sevt_1", [], 0)
    assert transport.calls == []
