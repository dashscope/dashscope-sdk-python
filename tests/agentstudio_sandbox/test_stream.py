"""SSE framing, replay, lifetime, and callback tests without external traffic."""

import asyncio
import json
import threading

import httpx
import pytest

from dashscope.applications.agentstudio.sandbox.agents import (
    AgentsClient,
    AsyncAgentsClient,
)
from dashscope.applications.agentstudio.sandbox.exceptions import SandboxAPIError
from dashscope.applications.agentstudio.sandbox.transport import (
    AsyncTransport,
    Transport,
)


def event(sequence, kind="message.delta", turn="at_one", **extra):
    return {"turn_id": turn, "sequence": sequence, "type": kind, **extra}


def frame(value, with_id=True):
    identifier = (
        "id: {}:{}\n".format(value["turn_id"], value["sequence"]) if with_id else ""
    )
    return (
        identifier + "event: " + value["type"] + "\ndata: " + json.dumps(value) + "\n\n"
    ).encode()


class Stream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self):
        self.closed = True


class AsyncStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            await asyncio.sleep(0)
            yield chunk

    async def aclose(self):
        self.closed = True


def test_sync_iteration_replay_cursor_multiline_terminal_and_borrowed_pool():
    seen = []
    multiline = (
        b'data: {"turn_id":"at_one",\ndata: "sequence":3,"type":"message.delta"}\n\n'
    )
    source = Stream(
        [
            b": keepalive\n\n",
            frame(event(2)),
            multiline[:14],
            multiline[14:],
            frame(event(4, "turn.completed")),
            frame(event(5)),
        ]
    )

    def handler(request):
        seen.append(request)
        if request.url.path.endswith("/events"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
                stream=source,
            )
        return httpx.Response(200, json={"data": {}})

    pool = httpx.Client(transport=httpx.MockTransport(handler))
    transport = Transport("https://unit.test", "platform-key", http_client=pool)
    try:
        with AgentsClient(transport).turn("at_one").subscribe(
            after_sequence=2
        ) as subscription:
            received = list(subscription)
        assert [item["sequence"] for item in received] == [3, 4]
        assert subscription.last_sequence == 4
        assert seen[0].headers["Last-Event-ID"] == "at_one:2"
        assert seen[0].url.params["after_seq"] == "2"
        assert source.closed
        assert len(seen) == 1 and seen[0].method == "GET"
        transport.close()
        assert pool.get("https://unit.test/alive").status_code == 200
    finally:
        transport.close()
        pool.close()


@pytest.mark.parametrize(
    "chunks",
    [
        [frame(event(2))],
        [frame(event(1, turn="at_wrong"))],
        [b"data: not-json\n\n"],
        [b'data: {"turn_id":"at_one","sequence":true,"type":"turn.started"}\n\n'],
        [frame(event(1))[:-1]],
        [
            b'id: at_one:99\ndata: {"turn_id":"at_one","sequence":1,"type":"turn.started"}\n\n'
        ],
    ],
)
def test_sync_invalid_events_fail_close_and_do_not_retry(chunks):
    seen = []
    source = Stream(chunks)

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=source
        )

    pool = httpx.Client(transport=httpx.MockTransport(handler))
    transport = Transport("https://unit.test", "platform-key", http_client=pool)
    try:
        with pytest.raises(SandboxAPIError) as error:
            with AgentsClient(transport).turn("at_one").subscribe() as subscription:
                list(subscription)
        assert error.value.code == "INVALID_RESPONSE"
        assert source.closed and len(seen) == 1
        assert "Last-Event-ID" not in seen[0].headers
    finally:
        transport.close()
        pool.close()


def test_sync_callback_uses_one_reader_and_propagates_handler_failure():
    source = Stream([frame(event(1)), frame(event(2, "turn.completed"))])
    pool = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=source
            )
        )
    )
    transport = Transport("https://unit.test", "platform-key", http_client=pool)
    threads = []
    received = []

    def callback(item):
        threads.append(threading.current_thread().ident)
        received.append(item["sequence"])

    try:
        subscription = AgentsClient(transport).turn("at_one").subscribe(callback)
        subscription.wait(2)
        assert received == [1, 2]
        assert len(set(threads)) == 1
        assert threads[0] != threading.current_thread().ident
        assert source.closed and subscription.last_sequence == 2
    finally:
        transport.close()
        pool.close()

    pool = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=Stream([frame(event(1))]),
            )
        )
    )
    transport = Transport("https://unit.test", "platform-key", http_client=pool)

    def failure(item):
        raise RuntimeError("callback failed")

    try:
        subscription = AgentsClient(transport).turn("at_one").subscribe(failure)
        with pytest.raises(RuntimeError, match="callback failed"):
            subscription.wait(2)
        assert subscription.last_sequence == 1
    finally:
        transport.close()
        pool.close()


def test_sync_sdk_close_disconnects_without_remote_cancel_and_invalid_media_closes():
    source = Stream([frame(event(1))])
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=source
        )

    pool = httpx.Client(transport=httpx.MockTransport(handler))
    transport = Transport("https://unit.test", "platform-key", http_client=pool)
    try:
        subscription = AgentsClient(transport).turn("at_one").subscribe()
        subscription.__enter__()
        transport.close()
        assert source.closed
        assert len(seen) == 1 and seen[0].method == "GET"
    finally:
        transport.close()
        pool.close()

    source = Stream([b"{}"])
    pool = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"Content-Type": "application/json"}, stream=source
            )
        )
    )
    transport = Transport("https://unit.test", "platform-key", http_client=pool)
    try:
        with pytest.raises(SandboxAPIError, match="text/event-stream"):
            with AgentsClient(transport).turn("at_one").subscribe():
                pass
        assert source.closed
    finally:
        transport.close()
        pool.close()


def test_async_iteration_and_ordered_awaitable_callback():
    async def run():
        sources = []
        seen = []

        async def handler(request):
            seen.append(request)
            source = AsyncStream([frame(event(1)), frame(event(2, "turn.completed"))])
            sources.append(source)
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=source
            )

        pool = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = AsyncTransport(
            "https://unit.test", "platform-key", http_client=pool
        )
        try:
            turn = AsyncAgentsClient(transport).turn("at_one")
            async with turn.subscribe() as subscription:
                received = [item["sequence"] async for item in subscription]
            assert received == [1, 2] and subscription.last_sequence == 2
            assert sources[0].closed
            callback_items = []
            tasks = []

            async def callback(item):
                await asyncio.sleep(0)
                tasks.append(asyncio.current_task())
                callback_items.append(item["sequence"])

            subscription = turn.subscribe(callback)
            await subscription.wait(2)
            assert callback_items == [1, 2] and len(set(tasks)) == 1
            assert sources[1].closed
            assert all(request.method == "GET" for request in seen)
        finally:
            await transport.aclose()
            await pool.aclose()

    asyncio.run(run())


def test_async_cancelled_reader_closes_http_subscription_only():
    async def run():
        waiting = asyncio.Event()
        source_closed = asyncio.Event()
        seen = []

        class BlockingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield frame(event(1))
                waiting.set()
                await asyncio.Event().wait()

            async def aclose(self):
                source_closed.set()

        async def handler(request):
            seen.append(request)
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=BlockingStream(),
            )

        pool = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = AsyncTransport(
            "https://unit.test", "platform-key", http_client=pool
        )
        try:
            subscription = (
                AsyncAgentsClient(transport)
                .turn("at_one")
                .subscribe(lambda event: None)
            )
            await asyncio.wait_for(waiting.wait(), 2)
            await subscription.aclose()
            assert source_closed.is_set()
            assert subscription.last_sequence == 1
            assert len(seen) == 1 and seen[0].method == "GET"
        finally:
            await transport.aclose()
            await pool.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["iterator", "callback"])
@pytest.mark.parametrize("status", [401, 404, 200])
def test_sync_sse_startup_failure_is_not_reported_as_empty_success(mode, status):
    code = "UNAUTHORIZED" if status == 401 else "NOT_FOUND"
    source = Stream([json.dumps({"error": {"code": code}}).encode()])
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            status, headers={"Content-Type": "application/json"}, stream=source
        )

    pool = httpx.Client(transport=httpx.MockTransport(handler))
    transport = Transport("https://unit.test", "platform-key", http_client=pool)
    try:
        subscription = (
            AgentsClient(transport)
            .turn("at_one")
            .subscribe((lambda item: None) if mode == "callback" else None)
        )
        with pytest.raises(SandboxAPIError) as failure:
            if mode == "callback":
                subscription.wait(2)
            else:
                list(subscription)
        assert failure.value.code == ("INVALID_RESPONSE" if status == 200 else code)
        assert source.closed
        assert len(requests) == 1 and requests[0].method == "GET"
        assert not transport._subscriptions
    finally:
        transport.close()
        pool.close()


@pytest.mark.parametrize("mode", ["iterator", "callback"])
@pytest.mark.parametrize("status", [401, 404, 200])
def test_async_sse_startup_failure_propagates_and_closes(mode, status):
    async def run():
        code = "UNAUTHORIZED" if status == 401 else "NOT_FOUND"
        source = AsyncStream([json.dumps({"error": {"code": code}}).encode()])
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(
                status, headers={"Content-Type": "application/json"}, stream=source
            )

        pool = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = AsyncTransport(
            "https://unit.test", "platform-key", http_client=pool
        )
        try:
            subscription = (
                AsyncAgentsClient(transport)
                .turn("at_one")
                .subscribe((lambda item: None) if mode == "callback" else None)
            )
            with pytest.raises(SandboxAPIError) as failure:
                if mode == "callback":
                    await subscription.wait(2)
                else:
                    _ = [item async for item in subscription]
            assert failure.value.code == ("INVALID_RESPONSE" if status == 200 else code)
            assert source.closed
            assert len(requests) == 1 and requests[0].method == "GET"
            assert not transport._subscriptions
        finally:
            await transport.aclose()
            await pool.aclose()

    asyncio.run(run())


def test_sync_external_close_unblocks_callback_reader_without_reporting_failure():
    reading = threading.Event()
    closed = threading.Event()
    requests = []

    class InterruptedStream(httpx.SyncByteStream):
        def __iter__(self):
            yield frame(event(1))
            reading.set()
            closed.wait(2)
            raise httpx.ReadError("reader interrupted by local close")

        def close(self):
            closed.set()

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=InterruptedStream(),
        )

    pool = httpx.Client(transport=httpx.MockTransport(handler))
    transport = Transport("https://unit.test", "platform-key", http_client=pool)
    try:
        subscription = (
            AgentsClient(transport).turn("at_one").subscribe(lambda item: None)
        )
        assert reading.wait(2)
        subscription.close()
        subscription.wait(2)
        assert closed.is_set()
        assert len(requests) == 1 and requests[0].method == "GET"
        assert subscription.last_sequence == 1
    finally:
        closed.set()
        transport.close()
        pool.close()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_expired_event_cursor_is_not_retried_or_reset(asynchronous):
    """410 must reach the caller; starting from zero could duplicate a Turn."""
    seen = []

    def reply(request):
        seen.append(request)
        return httpx.Response(
            410,
            headers={"x-request-id": "expired-cursor-request"},
            json={"error": {"code": "EVENTS_EXPIRED", "message": "Events expired"}},
        )

    if not asynchronous:
        with httpx.Client(transport=httpx.MockTransport(reply)) as pool:
            transport = Transport("https://unit.test", "platform-key", http_client=pool)
            try:
                with pytest.raises(SandboxAPIError) as error:
                    with AgentsClient(transport).turn("at_one").subscribe(
                        after_sequence=9
                    ) as events:
                        list(events)
            finally:
                transport.close()
    else:

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as pool:
                transport = AsyncTransport(
                    "https://unit.test", "platform-key", http_client=pool
                )
                try:
                    with pytest.raises(SandboxAPIError) as error:
                        async with AsyncAgentsClient(transport).turn(
                            "at_one"
                        ).subscribe(after_sequence=9) as events:
                            [event async for event in events]
                    return error
                finally:
                    await transport.aclose()

        error = asyncio.run(run())
    assert error.value.status_code == 410
    assert error.value.code == "EVENTS_EXPIRED"
    assert error.value.request_id == "expired-cursor-request"
    assert len(seen) == 1
    assert seen[0].url.params["after_seq"] == "9"
    assert seen[0].headers["Last-Event-ID"] == "at_one:9"
