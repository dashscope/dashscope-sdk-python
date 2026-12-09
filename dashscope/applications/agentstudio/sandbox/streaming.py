# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded SSE subscriptions. Disconnecting never cancels a remote Turn."""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
from typing import Any, AsyncIterator, Callable, Iterator, Optional, cast

from .exceptions import SandboxAPIError, SandboxWaitTimeoutError
from ._validation import positive

_TERMINAL = frozenset(("turn.completed", "turn.cancelled", "turn.failed"))
_MAX_EVENT_BYTES = 4 * 1024 * 1024
_MAX_SEQUENCE = 2**63 - 1


def _invalid(message: str) -> SandboxAPIError:
    return SandboxAPIError(message, code="INVALID_RESPONSE")


class _EventDecoder:
    """SSE framing and contiguous, turn-scoped replay validation."""

    def __init__(self, turn_id: str, sequence: int):
        if (
            isinstance(sequence, bool)
            or not isinstance(sequence, int)
            or not 0 <= sequence <= _MAX_SEQUENCE
        ):
            raise ValueError(
                "after_sequence must be a nonnegative 64-bit integer",
            )
        self.turn_id = turn_id
        self.last_sequence = sequence
        self._lines = []
        self._size = 0
        self._event_id: Optional[str] = None

    # The SSE state machine handles each protocol field explicitly.
    # pylint: disable-next=too-many-branches
    def feed(self, line: str) -> Optional[dict]:
        if line == "":
            if not self._lines:
                self._event_id = None
                return None
            try:
                event = json.loads("\n".join(self._lines))
            except (ValueError, RecursionError):
                raise _invalid("Invalid JSON in Turn event") from None
            finally:
                self._lines = []
                self._size = 0
            if (
                not isinstance(event, dict)
                or event.get("turn_id") != self.turn_id
            ):
                raise _invalid("Event belongs to an unexpected Turn")
            sequence = event.get("sequence")
            if (
                isinstance(sequence, bool)
                or not isinstance(sequence, int)
                or not 1 <= sequence <= _MAX_SEQUENCE
            ):
                raise _invalid("Invalid Turn event sequence")
            if (
                self._event_id is not None
                and self._event_id != f"{self.turn_id}:{sequence}"
            ):
                raise _invalid("Inconsistent Turn event identifier")
            self._event_id = None
            event_type = event.get("type")
            if not isinstance(event_type, str) or not event_type:
                raise _invalid("Missing Turn event type")
            if sequence <= self.last_sequence:
                return None
            if sequence != self.last_sequence + 1:
                raise _invalid("Gap in Turn event sequence")
            self.last_sequence = sequence
            return event
        if line.startswith(":"):
            return None
        field, separator, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._size += len(value.encode("utf-8")) + 1
            if self._size > _MAX_EVENT_BYTES:
                raise _invalid("Turn event exceeds the stream size limit")
            self._lines.append(value if separator else "")
        elif field == "id":
            self._event_id = value
        return None

    def eof(self) -> None:
        if self._lines:
            raise _invalid("Incomplete Turn event at end of stream")


def _headers(turn_id: str, sequence: int) -> dict:
    headers = {"Accept": "text/event-stream"}
    # The protocol rejects Last-Event-ID with sequence zero.
    if sequence:
        headers["Last-Event-ID"] = f"{turn_id}:{sequence}"
    return headers


def _check_response(response) -> None:
    media_type = (
        response.headers.get("Content-Type", "")
        .split(";", 1)[0]
        .strip()
        .lower()
    )
    if media_type != "text/event-stream":
        raise _invalid("Expected text/event-stream response")


class EventSubscription:
    """Iterate SSE events, or consume them on one callback reader thread.

    ``wait`` waits for a callback subscription to finish and propagates callback
    or stream failures. ``close`` only disconnects this HTTP subscription.
    No reconnect or Turn resubmission is performed automatically.
    """

    def __init__(
        self,
        transport,
        path: str,
        turn_id: str,
        after_sequence: int = 0,
        callback: Optional[Callable[[dict], Any]] = None,
    ):
        if callback is not None and not callable(callback):
            raise ValueError("callback must be callable")
        self._decoder = _EventDecoder(turn_id, after_sequence)
        self._transport = transport
        self._path = path + "/events"
        self._callback = callback
        self._context = None
        self._response = None
        self._closed = False
        self._iterator: Optional[Iterator[dict]] = None
        self._error: Optional[BaseException] = None
        self._completion = threading.Event()
        self._thread: Optional[threading.Thread] = None
        transport.register(self)
        if callback is not None:
            self._thread = threading.Thread(
                target=self._consume,
                name="dashscope-sandbox-sse",
                daemon=True,
            )
            self._thread.start()

    @property
    def last_sequence(self) -> int:
        return self._decoder.last_sequence

    def _open(self) -> None:
        if self._closed or self._response is not None:
            return
        self._context = self._transport.stream(
            "GET",
            self._path,
            headers=_headers(self._decoder.turn_id, self.last_sequence),
            params={"after_seq": self.last_sequence},
        )
        try:
            response = self._context.__enter__()
            if self._closed:
                response.close()
                self._context.__exit__(None, None, None)
                self._context = None
                return
            self._response = response
            _check_response(response)
        except BaseException:
            self.close()
            raise

    def _events(self) -> Iterator[dict]:
        # Connection errors must propagate; only read errors
        # caused by an explicit close may be ignored.
        self._open()
        try:
            if self._closed:
                return
            first = True
            for line in self._response.iter_lines():
                if self._closed:
                    return
                if first:
                    line = line.lstrip("\ufeff")
                    first = False
                event = self._decoder.feed(line)
                if event is not None:
                    yield event
                    if event["type"] in _TERMINAL:
                        return
            if not self._closed:
                self._decoder.eof()
        except Exception:
            if not self._closed:
                raise
        finally:
            self.close()

    def __iter__(self) -> Iterator[dict]:
        if self._callback is not None:
            raise ValueError("callback subscriptions cannot also be iterated")
        if self._iterator is None:
            self._iterator = self._events()
        return self._iterator

    def _consume(self) -> None:
        try:
            for event in self._events():
                cast(Callable[[dict], Any], self._callback)(event)
        except BaseException as error:
            self._error = error
        finally:
            self.close()
            self._completion.set()

    def wait(self, timeout: Optional[float] = None) -> None:
        if self._callback is None:
            raise ValueError(
                "wait requires a callback subscription; iterate events otherwise",
            )
        if timeout is not None:
            timeout = positive(timeout, "timeout")
        if not self._completion.wait(timeout):
            raise SandboxWaitTimeoutError(self._decoder.turn_id, "SUBSCRIBED")
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._response is not None:
                self._response.close()
            if self._context is not None and self._response is not None:
                self._context.__exit__(None, None, None)
                self._context = None
        finally:
            self._transport.unregister(self)

    def __enter__(self) -> EventSubscription:
        if self._callback is None:
            self._open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class AsyncEventSubscription:
    """Async iteration or one callback task, with local-only cancellation.

    A callback may be synchronous or return an awaitable; callbacks run in event
    order on the reader task. Avoid blocking work in synchronous callbacks.
    """

    def __init__(
        self,
        transport,
        path: str,
        turn_id: str,
        after_sequence: int = 0,
        callback: Optional[Callable[[dict], Any]] = None,
    ):
        if callback is not None and not callable(callback):
            raise ValueError("callback must be callable")
        self._decoder = _EventDecoder(turn_id, after_sequence)
        self._transport = transport
        self._path = path + "/events"
        self._callback = callback
        self._context = None
        self._response = None
        self._closed = False
        self._iterator: Optional[AsyncIterator[dict]] = None
        self._task: Optional[asyncio.Task] = None
        transport.register(self)
        if callback is not None:
            try:
                self._task = asyncio.get_running_loop().create_task(
                    self._consume(),
                )
            except BaseException:
                transport.unregister(self)
                raise

    @property
    def last_sequence(self) -> int:
        return self._decoder.last_sequence

    async def _open(self) -> None:
        if self._closed or self._response is not None:
            return
        self._context = self._transport.stream(
            "GET",
            self._path,
            headers=_headers(self._decoder.turn_id, self.last_sequence),
            params={"after_seq": self.last_sequence},
        )
        try:
            response = await self._context.__aenter__()
            if self._closed:
                await response.aclose()
                await self._context.__aexit__(None, None, None)
                self._context = None
                return
            self._response = response
            _check_response(response)
        except BaseException:
            await self.aclose()
            raise

    async def _events(self) -> AsyncIterator[dict]:
        try:
            await self._open()
            if self._closed:
                return
            first = True
            async for line in self._response.aiter_lines():
                if self._closed:
                    return
                if first:
                    line = line.lstrip("\ufeff")
                    first = False
                event = self._decoder.feed(line)
                if event is not None:
                    yield event
                    if event["type"] in _TERMINAL:
                        return
            if not self._closed:
                self._decoder.eof()
        finally:
            await self.aclose()

    def __aiter__(self) -> AsyncIterator[dict]:
        if self._callback is not None:
            raise ValueError("callback subscriptions cannot also be iterated")
        if self._iterator is None:
            self._iterator = self._events()
        return self._iterator

    async def _consume(self) -> None:
        events = self._events()
        try:
            async for event in events:
                result = cast(Callable[[dict], Any], self._callback)(event)
                if inspect.isawaitable(result):
                    await result
        finally:
            await events.aclose()
            await self.aclose()

    async def wait(self, timeout: Optional[float] = None) -> None:
        if self._task is None:
            raise ValueError(
                "wait requires a callback subscription; iterate events otherwise",
            )
        if timeout is not None:
            timeout = positive(timeout, "timeout")
        try:
            await asyncio.wait_for(asyncio.shield(self._task), timeout)
        except asyncio.TimeoutError:
            raise SandboxWaitTimeoutError(
                self._decoder.turn_id,
                "SUBSCRIBED",
            ) from None
        except asyncio.CancelledError:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._response is not None:
                await self._response.aclose()
            if self._context is not None and self._response is not None:
                await self._context.__aexit__(None, None, None)
                self._context = None
        finally:
            self._transport.unregister(self)
            if (
                self._task is not None
                and self._task is not asyncio.current_task()
                and not self._task.done()
            ):
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass

    async def __aenter__(self) -> AsyncEventSubscription:
        if self._callback is None:
            await self._open()
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.aclose()
