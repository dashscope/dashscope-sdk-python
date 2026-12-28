# -*- coding: utf-8 -*-
"""SessionEvents.send delivery serialization and request-body contract."""

from types import SimpleNamespace

import pytest

from dashscope.applications.agentstudio import DeliveryMode
from dashscope.applications.agentstudio.resources.session_events import (
    AsyncSessionEvents,
    SessionEvents,
)
from dashscope.applications.agentstudio.types.params import (
    SessionEventSendParams,
)


def _message():
    return [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "text", "text": "hi"}],
        },
    ]


def test_delivery_serializes_enum_and_string_to_lowercase_wire():
    assert SessionEventSendParams(
        input=_message(),
        delivery=DeliveryMode.STEER,
    ).to_dict() == {"input": _message(), "delivery": "steer"}
    assert SessionEventSendParams(
        input=_message(),
        delivery="next_turn",
    ).to_dict() == {"input": _message(), "delivery": "next_turn"}


def test_delivery_omitted_when_not_given():
    assert SessionEventSendParams(input=_message()).to_dict() == {
        "input": _message(),
    }


def test_invalid_delivery_raises_before_transport():
    with pytest.raises(ValueError):
        SessionEventSendParams(input=_message(), delivery="bogus")


class _SyncTransport:
    def __init__(self):
        self.calls = []

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        return SimpleNamespace(data={})


class _AsyncTransport(_SyncTransport):
    # pylint: disable-next=invalid-overridden-method
    async def request(self, method, path, **kwargs):  # type: ignore[override]
        self.calls.append((method, path, kwargs))
        return SimpleNamespace(data={})


def test_sync_send_writes_delivery_field():
    transport = _SyncTransport()
    events = SessionEvents(SimpleNamespace(transport=transport))
    events.send("sesn_1", _message(), delivery=DeliveryMode.STEER)
    assert transport.calls[-1] == (
        "POST",
        "/sessions/sesn_1/events",
        {"json": {"input": _message(), "delivery": "steer"}},
    )


@pytest.mark.asyncio
async def test_async_send_writes_delivery_field():
    transport = _AsyncTransport()
    events = AsyncSessionEvents(SimpleNamespace(transport=transport))
    await events.send("sesn_1", _message(), delivery=DeliveryMode.STEER)
    assert transport.calls[-1][2]["json"] == {
        "input": _message(),
        "delivery": "steer",
    }
